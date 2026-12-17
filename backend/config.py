"""Load the host tuning profile and pair it with a calibrated camera."""
from importlib import import_module
import json
import math
from pathlib import Path
import sys

from .ah1.pico.controller import MAX_AGE_MS, MAX_YAW_DEG, SETTLE_MS, ARM_LIMIT_MS, HOLD_LIMIT_MS

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = Path(__file__).with_name("config.json")


def _merge(dst, values, *, strict=True):
    """Small local overrides are enough. A misspelled tuning key is an error."""
    if not isinstance(values, dict):
        raise ValueError("Expected a JSON object of settings")
    for key, value in values.items():
        if strict and key not in dst:
            raise ValueError(f"Unknown control setting {key!r}")
        if isinstance(dst.get(key), dict):
            if not isinstance(value, dict):
                raise ValueError(f"Expected a group of settings for {key}")
            _merge(dst[key], value, strict=strict)
        else:
            dst[key] = value


def load_config(profile="sim", path=None):
    cfg = json.loads(DEFAULTS.read_text())
    profiles = cfg.pop("profiles")
    if profile not in profiles:
        raise ValueError(f"Unknown profile {profile}")
    _merge(cfg, profiles[profile])
    if path:
        overlay = json.loads(Path(path).read_text())
        if not isinstance(overlay, dict):
            raise ValueError("Expected a JSON object of control settings")
        specific = overlay.pop("profiles", {})
        if not isinstance(specific, dict) or specific.keys() - profiles.keys():
            raise ValueError("Profiles must be sim or physical")
        _merge(cfg, overlay)
        _merge(cfg, specific.get(profile, {}))
    validate(cfg)
    return cfg


def add_pid_options(parser):
    for key, name in (("kp", "proportional"), ("ki", "integral"), ("kd", "derivative")):
        parser.add_argument("--" + key, type=float, help=f"Override yaw {name} gain for this run")


def apply_pid_options(cfg, args):
    for key in ("kp", "ki", "kd"):
        value = getattr(args, key)
        if value is not None:
            cfg["pid"][key] = value
    validate(cfg)


def pid_label(pid):
    return f"Kp {pid['kp']:g}    Ki {pid['ki']:g}    Kd {pid['kd']:g}"


def validate(cfg):
    zeros = {"device", "kp", "ki", "kd", "integral_limit_deg", "derivative_tau_s", "cooldown_s"}
    zeros.update({"yaw_lead_s", "hoop_gap_s", "command_delay_s", "ramp_ms"})
    ints = {"device", "width", "height", "present_frames", "empty_frames", "preload_frames", "baud"}
    ints.update({"ramp_ms", "reacquire_frames", "unknown_allowance"})
    zeros.add("unknown_allowance")
    for section, values in cfg.items():
        for key, val in values.items():
            if key in ("policy", "directory"):
                ok = isinstance(val, str) and bool(val.strip())
            elif key in ("enabled", "fit_sinusoid"):
                ok = type(val) is bool
            else:
                ok = (type(val) in (int, float) and math.isfinite(val)
                      and (val >= 0 if key in zeros else val > 0)
                      and (key not in ints or type(val) is int))
            if not ok:
                raise ValueError(f"Invalid {section}.{key} = {val!r}")
    yaw, com = cfg["yaw"], cfg["communication"]
    if cfg["ball"]["unknown_allowance"] > 5:
        raise ValueError("Cup unknown allowance must be 0–5 frames")
    kf = cfg["yaw_filter"]
    if (kf["command_delay_s"] > .3 or not .005 <= kf["response_s"] <= 1
            or not .01 <= kf["measurement_deg"] <= 5 or not 1 <= kf["accel_deg_s2"] <= 100000):
        raise ValueError("Invalid yaw filter timing or noise")
    if (yaw["limit_deg"] > MAX_YAW_DEG or max(yaw["tolerance_deg"], yaw["fire_tolerance_deg"]) > yaw["limit_deg"]
            or yaw["settle_ms"] < SETTLE_MS or com["max_age_ms"] > MAX_AGE_MS
            or cfg["fsm"]["arm_timeout_s"] * 1000 > ARM_LIMIT_MS
            or cfg["fsm"]["max_hold_s"] * 1000 > HOLD_LIMIT_MS):
        raise ValueError("Host timing or travel exceeds the Pico limits")
    if cfg["prediction"]["horizon_s"] > 1:
        raise ValueError("Prediction horizon must be at most 1 s")
    tracking = cfg["yaw_tracking"]
    if not 2 <= tracking["reacquire_frames"] <= 10:
        raise ValueError("Yaw recovery requires 2–10 consecutive readings")
    if tracking["smoothing_s"] > .5 or tracking["accel_deg_s2"] > 10000 or tracking["ramp_ms"] > 60:
        raise ValueError("Invalid yaw tracking smoothing, acceleration or ramp")
    if cfg["prediction"]["yaw_lead_s"] > .3 or cfg["prediction"]["hoop_gap_s"] > .3:
        raise ValueError("Yaw lead and hoop gaps are limited to 300 ms")
    fsm = cfg["fsm"]
    if fsm["preload_timeout_s"] >= fsm["arm_timeout_s"]:
        raise ValueError("The preload timeout must fit inside the authorization period")
    if fsm["recovery_timeout_s"] <= fsm["cooldown_s"]:
        raise ValueError("Recovery must allow time for cooldown")


def vision_module():
    folder = str(ROOT / "vision_detection")
    if folder not in sys.path:
        sys.path.insert(0, folder)
    return import_module("vision")


def vision_config(cfg, simulated, calibration=None):
    vision = vision_module()
    camera = dict(cfg["camera"])
    camera.pop("device")
    v = vision.rig_config(simulated=simulated)
    if calibration:
        saved = vision.read_config(calibration)
        if "launcher" not in saved or "references" not in saved:
            raise ValueError("Calibrate with the three-marker --rig profile")
        # Older calibrations predate the separate lever, cup and velocity settings.
        _merge(v, saved, strict=False)
    if "matrix" in v["camera"] and any(camera[k] != v["camera"][k] for k in ("width", "height")):
        raise ValueError("Control resolution differs from lens calibration. Match the profile or recalibrate.")
    v["camera"].update(camera)
    v["prediction"].update({k: cfg["prediction"][k] for k in ("horizon_s", "fit_sinusoid")})
    return v


def make_policy(cfg, v, center_px=None, px_per_degree=None):
    from .ah1.policies import CamPolicy, RailPolicy, PixelPolicy
    p = cfg["prediction"]
    name = p["policy"]
    if name == "predict":
        from .aim.hoop import PredictPolicy
        return PredictPolicy(p)
    if name == "cam":
        return CamPolicy(p["horizon_s"], period_s=p["period_s"],
                         max_fit_error_m=p["max_fit_error_m"], max_spread_m=p["max_spread_m"])
    if name == "rail":
        if not v["camera"].get("matrix"):
            raise ValueError("Rail policy requires lens calibration")
        return RailPolicy(v["camera"], p["horizon_s"])
    if name == "pixel":
        if center_px is None or px_per_degree is None:
            raise ValueError("Set --center-px and --px-per-degree for pixel control")
        return PixelPolicy(center_px, px_per_degree, p["horizon_s"])
    module, sep, symbol = name.partition(":")
    if not sep:
        raise ValueError("Select predict, cam, rail, pixel or module:callable")
    return getattr(import_module(module), symbol)

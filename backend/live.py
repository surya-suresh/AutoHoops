"""Shared camera calibration and startup options for the USB station and yaw tool."""
import hashlib
import json
from pathlib import Path

from .config import ROOT, add_pid_options, apply_pid_options, load_config, vision_config

OUTPUT = ROOT / "output/vision"
CALIBRATION = OUTPUT / "rig-verify/centered-yaw.json"
MAP = Path(__file__).with_name("yaw_map.json")


def profile_id(source, profile):
    # existing center files include the original 466 ms setting in the hash.
    # changing lookahead has no effect on the camera or the mechanical zero.
    if "horizon_s" in profile.get("prediction", {}):
        profile = dict(profile, prediction=dict(profile["prediction"], horizon_s=.466))
    # older camera files inherited this default when the center was recorded.
    if "rim" in profile.get("hoop", {}):
        profile = dict(profile, hoop={"enabled": True, **profile["hoop"]})
    return hashlib.sha256(json.dumps([source, profile], sort_keys=True).encode()).hexdigest()


def camera_profile(args, cfg, axes):
    profile = vision_config(cfg, False, args.config)
    if args.port:
        digest = profile_id(args.source, profile)
        for axis in axes:
            ref = json.loads((OUTPUT / axis / "center.json").read_text())
            if (ref.get("axis", "yaw") != axis or ref.get("aligned_us") != 1500
                    or ref.get("profile") != digest):
                raise ValueError(f"Check {axis} alignment and recorded camera profile")
    return profile


def live_options(parser):
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true", help="Synthetic camera and servos")
    mode.add_argument("--port", help="Enable Pico USB control. Omit for camera preview.")
    parser.add_argument("--source", type=int, default=0)
    parser.add_argument("--config", type=Path, default=CALIBRATION)
    parser.add_argument("--control-config", type=Path)
    parser.add_argument("--mapping", type=Path, default=MAP)
    parser.add_argument("--horizon-s", type=float, help="Fire command to rim crossing, including lever delay")
    add_pid_options(parser)
    args = parser.parse_args()
    if args.source < 0:
        parser.error("Use a nonnegative camera index")
    cfg = load_config("physical", args.control_config)
    if args.horizon_s is not None:
        cfg["prediction"]["horizon_s"] = args.horizon_s
    apply_pid_options(cfg, args)
    return args, cfg

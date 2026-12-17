"""Operator console. This module only consumes snapshots and never drives the rig."""
import cv2
import numpy as np

from .control import measured_yaw


def _val(value, digits=1, unit=""):
    return "--" if value is None else f"{value:.{digits}f}{unit}"


def _fit_label(rig):
    status = rig.get("status", "missing")
    failure = rig.get("fit_rejection")
    if failure:
        reason = failure["reason"]
        scale, digits, unit = {"error_px": (1, 2, "px"), "yaw_deg": (1, 1, "deg"),
                               "offset_m": (1000, 1, "mm")}[reason]
        name = {"error_px": failure["fit"], "yaw_deg": "yaw", "offset_m": "rail"}[reason]
        return f"{name} {abs(failure['value'])*scale:.{digits}f} > {failure['limit']*scale:g} {unit}"
    if rig.get("joint_error_px") is not None and rig.get("max_joint_error_px") is not None:
        return f"{status}  {rig['joint_error_px']:.2f} / {rig['max_joint_error_px']:g} px"
    return status


def dashboard(image, state, game, metrics, draw, *, hardware=False):
    """Annotate a copy at the native camera resolution and add a status panel."""
    frame = draw(image.copy(), state, show_diagnostics=False)
    h, w = frame.shape[:2]
    out = np.full((max(h, 700), w + 378, 3), (29, 24, 20), np.uint8)
    out[:h, :w] = frame
    white, muted, green, amber = (244, 242, 238), (172, 161, 147), (167, 226, 97), (84, 184, 255)
    left, right = w + 20, out.shape[1] - 20

    def text(s, y, color=white, size=.54, x=left):
        cv2.putText(out, str(s), (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)

    def row(y, name, value, color=white):
        text(name, y, muted)
        text(value, y, color, x=right - cv2.getTextSize(value, cv2.FONT_HERSHEY_SIMPLEX, .54, 1)[0][0])

    def heading(y, s):
        cv2.line(out, (left, y-25), (right, y-25), (65, 58, 50))
        text(s, y, green, .48)

    launcher = state.get("launcher") or {}
    rig = state.get("rig") or {}
    present = launcher.get("ball_in_cup")
    actual, velocity = rig.get("hoop_offset_m"), rig.get("hoop_velocity_m_s")
    text("AUTOHOOPS   /   REV 3.3", 32, muted, .56)
    text(game["game_state"].replace("_", " ").upper(), 73, white, .90)
    fault = game["fault"]
    message = "PICO   " + game["phase"].upper()
    if game["authorized"]:
        message += "   /   ARMED"
    if fault:
        message = "FAULT   " + fault
    stale = metrics.get("stale")
    if stale:
        if not fault:
            message = "WAITING FOR CAMERA"
    text(message, 102, amber if fault or game["authorized"] else green)
    count = len(rig.get("corners_px", {}))
    text(f"Tags  {count}/3", 129, green if count == 3 and not stale else amber)
    yaw_ok = not stale and measured_yaw(launcher) is not None and launcher.get("status") == "tracked"
    rail_ok = not stale and rig.get("hoop_status") == "tracked" and actual is not None
    text("Yaw  OK" if yaw_ok else "Yaw  --", 129, green if yaw_ok else amber, x=left+126)
    text("Rail  OK" if rail_ok else "Rail  --", 129, green if rail_ok else amber, x=left+246)
    cup = {True: "ball", False: "empty", None: "unknown"}[present]
    if present is None and launcher.get("ball_near_cup"):
        cup = "ball nearby"
    angle = _val(launcher.get("lever_deg"), 0, " deg")
    row(154, "Cup  /  lever", f"{cup} / {launcher.get('lever', '--')} {angle}")
    seen = launcher.get("preload_observed") is True
    detail = "in range" if seen else "--"
    if game["game_state"] == "preloading":
        detail += f"   {game['preload_count']} frames"
    if game["game_state"] == "waiting_for_ball":
        row(179, "Ball confirmation", f"{game['present_count']} / {game['present_frames']} frames")
    elif game.get("ball_loaded") and game["game_state"] != "preloading":
        row(179, "Ball latched", "preloaded" if seen else "yes", green)
    else:
        row(179, "Preload", detail, green if seen else white)
    heading(217, "YAW    /    DEGREES")
    if launcher.get("yaw_source"):
        text("Tag to floor", 217, muted, .47, x=right-105)
    source = "Tag" if "marker_yaw_deg" in launcher else "Measured"
    row(241, source + "  /  target", _val(measured_yaw(launcher), 2) + " / " + _val(game["target_deg"], 2))
    row(263, "Command  /  error", _val(game["command_deg"], 2) + " / " + _val(game["error_deg"], 2))
    row(285, "Kp    Ki    Kd", "   ".join(f"{game['pid_gains'][k]:g}" for k in ("kp", "ki", "kd")))
    row(307, "P     I     D", "   ".join(_val(game["pid"][k], 2) for k in ("p", "i", "d")))
    row(329, "Settled  /  window", " / ".join("yes" if game[k] else "no" for k in ("settled", "window_open")))
    heading(376, "HOOP    /    " + rig.get("hoop_status", "rail").upper())
    if rig.get("rim_check_px") is not None:
        text(f"Red gap {rig['rim_check_px']:.1f} px", 376, muted, .46, x=right-135)
    row(399, "Position", _val(None if actual is None else actual*1000, 1, " mm"))
    row(423, "Velocity", _val(None if velocity is None else velocity*1000, 1, " mm/s"))
    mode = game["policy"] if ":" not in game["policy"] else "custom"
    row(447, f"{mode.capitalize()} +{game['horizon_s']*1000:.0f} ms", _val(metrics.get("forecast_mm"), 1, " mm"))
    text("3-tag model    " + ("camera stalled" if stale else _fit_label(rig)), 471, muted, .46)
    heading(507, metrics["link"] + "    /    " + str(game["launches"]) + " CONFIRMED")
    if "source_fps" in metrics:
        row(534, "Simulated source", _val(metrics["source_fps"], 1, " fps"))
    else:
        row(534, "Vision  /  camera", _val(metrics.get("vision_fps")) + " / " + _val(metrics.get("capture_fps"), 1, " fps"))
    row(561, "Read to state", _val(metrics.get("latency_ms"), 1, " ms"))
    row(588, "USB round trip", _val(metrics.get("usb_ms"), 1, " ms"))
    row(615, "Skipped  /  capture", f"{metrics.get('capture_drops', 0)} / {metrics.get('captured', 0)}")
    heading(664, "A    Request shot       S    Cancel")
    text("R    Reset fault      Q    Quit" + ("" if hardware else "      K    Board"), 688, green, .48)
    return out

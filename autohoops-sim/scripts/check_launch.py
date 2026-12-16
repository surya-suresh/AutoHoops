"""Check the built red lane against the blue-lane flight observations."""

import argparse
import csv
from pathlib import Path

import numpy as np

from simulation.config import ROOT
from simulation.sim import Simulation

DATA = ROOT / "outputs" / "launch_calibration" / "shot_timing.csv"


def observations(path=DATA):
    """Refit five side-view centroids. The original MOV has 15 samples/s."""
    with path.open() as f:
        for row in csv.DictReader(f):
            if row["fit_status"] != "fit":
                continue
            t = np.arange(5) / 15
            x, y = np.array([[float(row[f"{k}{i}_px"] or "nan") for i in range(5)] for k in "xy"])
            ok = np.isfinite(x + y)
            dx = np.polyfit(t[ok], x[ok], 1)[0]
            a, b, c = np.polyfit(t[ok], y[ok], 2)
            t0 = min(np.roots([a, b, c - 92]))  # estimated resting ball row
            t1 = max(np.roots([a, b, c - 52]))  # approximate rim row
            # Independent scale check under the weak-perspective approximation.
            scale = 2 * a / 9.81
            yield int(row["shot"]), t1 - t0, dx / scale, -(2 * a * t0 + b) / scale


def report(shot, offset, data):
    load = shot.ball_load()
    unit = " per gram" if load["per_gram"] else f" for {load['mass_g']:g} g (assumed)"
    print("Red lane   |   all heights from the original support surface")
    if shot.drive:
        print(f"Rig {shot.drive.nose}   |   riser {1000*shot.world_offset[2]:.0f} mm"
              f"   |   cam delay {1000*shot.fired_at:.1f} ms")
        if shot.flight_s is not None:
            print(f"Command to descending rim height {1000*(shot.fired_at + shot.flight_s):.1f} ms")
    depth, planar = shot.swivel_distances(offset)
    run, _, rise = (shot.cup - shot.neutral_rim) * [1000, 1000, -1000]
    print(f"Swivel to rim center   |   {depth*1000:.1f} mm along lane   |   {planar*1000:.1f} mm"
          f" horizontally at {offset*1000:+.1f} mm lateral offset")
    print(f"Ball to rim along lane {run:.1f} mm   |   rise {rise:.1f} mm")
    print(f"Ball {2000*shot.ball_radius:.1f} mm   |   opening {2000*shot.hoop.rim_inner_radius:.1f} mm"
          f"   |   radial clearance {1000*shot.clearance:.1f} mm")
    up = shot.velocity[2]
    angle = np.degrees(np.arcsin(up / shot.speed))
    print(f"Release {shot.speed:.3f} m/s at {angle:.1f} deg   |   yaw {shot.yaw_deg:g} deg"
          f"   |   energy {shot.energy_scale:.3f}x")
    print(f"Height {1000*shot.cup[2]:.1f} mm at release, {1000*shot.apex[2]:.1f} mm"
          f" at {1000*shot.apex_s:.1f} ms, rim {1000*shot.neutral_rim[2]:.1f} mm")
    if shot.flight_s is None:
        print("The ball never reaches rim height.")
    else:
        t = shot.flight_s
        dx, dy, _ = (shot.crossing - shot.neutral_rim - [0, offset, 0]) * 1000
        print(f"Unobstructed descent to rim height {1000*t:.1f} ms   |   {abs(dx):.1f} mm {'short' if dx >= 0 else 'long'}"
              f"   |   lateral error {dy:+.1f} mm")
    print(f"Simulated result at {1000*offset:+.1f} mm offset   |   {shot.last_result}"
          f"   |   {shot.contact or 'clear pass'} at {1000*(shot.end_s if shot.contact else shot.clear_s):.1f} ms")
    print(f"Assumed ball stroke {1000*shot.stroke:.2f} mm   |   lift {1000*shot.lift:.2f} mm")
    print(f"Translational energy {1000*load['kinetic_J']:.3f} mJ{unit}"
          f"   |   net impulse {1000*load['impulse_Ns']:.3f} mN s{unit}")
    print(f"Mean tangential force on ball including lift {load['mean_force_N']:.3f} N{unit}."
          " Tab force and spring losses are unknown.")
    _, times, vx, vz = data.T
    print(f"Clip   |   {len(times)} usable arcs   |   median {1000*np.median(times):.1f} ms"
          f"   |   median components from apparent curvature {np.median(vx):.3f}, {np.median(vz):.3f} m/s")
    if shot.flight_s is not None:
        error = np.abs(times[20:] - shot.flight_s)
        print(f"Mean absolute difference vs final {len(error)} timing fits {1000*error.mean():.1f} ms"
              " (same video, no independent physical validation)")


def plot(shot, offset, data, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    ink, muted, teal, orange = "#162f43", "#577181", "#007e78", "#e77427"
    fig, (ax, timing) = plt.subplots(1, 2, figsize=(13.5, 6.5), width_ratios=(1.35, 1))
    fig.subplots_adjust(left=.07, right=.965, top=.78, bottom=.22, wspace=.25)
    fig.text(.055, .91, "AutoHoops    /    Red lane", color=ink, fontsize=22, weight="bold")
    fig.text(.055, .852, f"Gravity-only flight    •    {shot.speed:.2f} m/s at release    •    "
             f"{shot.energy_scale:.3f}× reference energy    •    {shot.yaw_deg:+.1f}° yaw    •    "
             f"hoop offset {1000*offset:+.1f} mm", color=muted, fontsize=12)
    for panel in (ax, timing):
        panel.spines[["top", "right"]].set_visible(False)
        panel.spines[["left", "bottom"]].set_color("#b8cbd1")
        panel.tick_params(colors=muted)
        panel.grid(axis="y", color="#e3ebee", lw=.8)
        panel.set_axisbelow(True)
    def side(p):
        return ((shot.axis[0] - p[0]) * 1000, p[2] * 1000)
    x, z = side(shot.neutral_rim)
    ax.set_aspect("equal")
    ax.set(xlabel="Distance from swivel toward hoop (mm)", ylabel="Height above original support plane (mm)")
    ax.axvline(0, color=muted, linestyle=":", lw=1.1)
    ax.vlines(x, 0, z, color=muted, linestyle=":", lw=1.1)
    ax.annotate("", xy=(x, 22), xytext=(0, 22), arrowprops=dict(arrowstyle="<->", color=teal))
    ax.text(x / 2, 31, f"{x:.0f} mm   swivel to rim", ha="center", color=teal, weight="bold")
    r, R = 1000 * shot.hoop.rim_inner_radius, 1000 * shot.hoop.rim_outer_radius
    for edge in (x - R, x + r):
        ax.add_patch(Rectangle((edge, z - shot.hoop.rim_band_height*1000), R-r,
                               shot.hoop.rim_band_height*1000, color="#ba4535"))
    board = shot.hoop.board_box_c
    ax.add_patch(Rectangle(side(shot.hoop.carriage_origin + [board[1][0], 0, board[0][2]]),
                           1000*board[1][0], 1000*(board[1][2]-board[0][2]), color="#c4d3db"))
    tmax = shot.end_s if shot.contact else shot.flight_s
    pts = np.array([side(shot.trajectory(t)) for t in np.linspace(0, tmax, 201)])
    ax.plot(*pts.T, lw=2.5, color=teal)
    for t in np.arange(0, tmax, .05):
        ax.add_patch(Circle(side(shot.trajectory(t)), 1000*shot.ball_radius, color=orange,
                            alpha=1 if t == 0 else .34))
    ax.add_patch(Circle(pts[-1], 1000*shot.ball_radius, fc="none", ec=orange, lw=2))
    ax.annotate(f"Peak {1000*shot.apex[2]:.0f} mm", side(shot.apex), xytext=(0, 19),
                textcoords="offset points", ha="center", color=ink)
    ax.annotate(f"Rim {z:.0f} mm", (x, z), xytext=(-15, -33), textcoords="offset points",
                ha="center", color=ink)
    ax.set_xlim(-60, 300)
    ax.set_ylim(0, max(315, 1000*shot.apex[2]+45))
    ids, times = data.T[:2]
    timing.scatter(ids[:20], times[:20]*1000, s=32, c=muted, label="First 20 fitted arcs")
    timing.scatter(ids[20:], times[20:]*1000, s=38, c=orange, label="Final 10 fitted arcs")
    if shot.flight_s is not None:
        timing.axhline(shot.flight_s*1000, color=teal, lw=2, label=f"Model  {shot.flight_s*1000:.1f} ms")
    timing.set(xlabel="Shot number in original video", ylabel="Time to descending rim height (ms)")
    timing.set_ylim(min(340, timing.get_ylim()[0]-3), max(396, timing.get_ylim()[1]+20))
    timing.legend(loc="upper left", frameon=False, ncols=2, fontsize=9)
    fig.text(.055, .09, "Orange silhouettes are 50 ms apart. The side view omits lateral motion.",
             color=ink, fontsize=11)
    fig.text(.055, .048, "The blue-lane recording supplies timing. The red-lane reference assumes symmetry and a centered shot. Five clipped arcs were excluded.",
             color=muted, fontsize=10)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mechanism", action="store_true", help="fit the rev 3.3 rig and include cam delay")
    parser.add_argument("--mass-g", type=float, help="override the configured mass of one ball in grams")
    parser.add_argument("--tab-drop-mm", type=float, help="rigid tab stroke before extra flex")
    parser.add_argument("--yaw-deg", type=float, default=0)
    parser.add_argument("--offset-mm", type=float, default=0, help="fixed lateral hoop position")
    parser.add_argument("--plot", type=Path, help="save scaled side view and timing comparison")
    parser.add_argument("--clip-median", action="store_true",
                        help="use the apparent velocity components from the blue-lane video")
    power = parser.add_mutually_exclusive_group()
    power.add_argument("--energy", type=float, help="factor on nominal launch kinetic energy")
    power.add_argument("--force-n", type=float, help="mean tangential contact force at the ball, in N")
    args = parser.parse_args()
    cfg = {}
    if args.mechanism:
        cfg["mechanism"] = {"enabled": True}
    data = np.array(list(observations()))
    if args.clip_median:
        vx, vz = np.median(data[:, 2:], axis=0)
        cfg["shot"] = dict(forward_mps=float(vx), up_mps=float(vz))
    if args.tab_drop_mm is not None:
        cfg["launcher"] = {"arm": {"max_drop": args.tab_drop_mm / 1000}}
    if args.mass_g is not None:
        cfg["balls"] = {"mass_g": args.mass_g}
    try:
        sim = Simulation(with_renderer=False, overrides={"product": cfg})
        sim.set_shooting(True)
        shot = sim.shot
        if shot.drive:
            if args.tab_drop_mm is not None:
                parser.error("The fitted cam determines tab travel. Omit --tab-drop-mm.")
            if abs(args.yaw_deg) > shot.drive.yaw_limit:
                parser.error("Requested yaw exceeds the servo range.")
            shot.drive.pose(yaw=args.yaw_deg)
        sim.set_manual_position(args.offset_mm / 1000)
        scale = shot.energy_scale if args.energy is None else args.energy
        if args.force_n is not None:
            scale = shot.energy_from_force(args.force_n)
        shot.configure(args.yaw_deg, scale)
        if not shot.release(0):
            parser.error("The configured cam pose and travel cannot release the lever.")
        sim.step(shot.fired_at + shot.floor_s + 0.001)
        report(shot, sim.hoop_offset("red"), data)
        if args.plot:
            plot(shot, sim.hoop_offset("red"), data, args.plot)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

# AutoHoops scale and flight check

**The model puts the swivel axis 230 mm from the center of a centered hoop, measured horizontally.** The ball starts another 25.8 mm behind the axis at zero yaw. Its center rises from 64.7 mm at release to the 170 mm rim plane, a difference of 105.3 mm. Heights start at the support plane of the original plastic feet.

[Watch three shots at quarter speed](shots.mp4) · [Check dimensions against the game](measurements.csv) · [Compare the tower](side_view.jpg) · [Compare the lane](side_lane.jpg)

![Scaled side view and flight times from 30 trajectories](reference.png)

## How to check the horizontal distance

Put the hoop at the middle of its travel. Use a square or plumb line to transfer the center of the circular swivel and the center of the rim to the table. Measure between those marks along the length of the court. If the rim is displaced sideways, measure that displacement separately. A tape stretched from the turntable up to the rim includes a vertical component.

| What the two marks represent | Horizontal distance |
|---|---:|
| Swivel center to centered rim center | 230 mm (9.06 in) |
| Swivel center to rim center with 27.5 mm sideways displacement | 231.6 mm (9.12 in) |
| Swivel center to nearest outside edge of centered rim | 200.5 mm |
| Ball center to centered rim center at zero yaw | 255.8 mm |
| Swivel center to front of backboard body | 269.1 mm |

For a sideways displacement of *s* millimeters, the horizontal straight-line distance is √(230² + *s*²) mm. Turning the launcher rotates the cup around the same swivel axis. In the model the swivel and rim centers sit 301.1 and 71.1 mm from the center of the tower along the lane. Their difference is 230 mm. The 9.6 mm gap between the outer rim and backboard is inferred to close that dimension.

## Measurement evidence

- **Depth.** The 19-view fit to `depth_measurements.mov` used the 100, 200 and 300 mm tape marks where visible, court landmarks, housing features and arcs of the rim and rotating disk. It fitted camera poses and used radius estimates of 29.5 mm and 30.6 mm. Changing the focal length assumption gave 226.4–230.5 mm along the lane and 27.5 mm sideways. The [sensitivity table](depth_sensitivity.csv) lists the fits in the tape coordinate system. Their heights vary more than their horizontal distances. The side view favors the taller solutions. Use **about 230 mm with a practical allowance of ±5 mm** until checked directly. This allowance is an estimate, not a statistical confidence interval.
- **Height.** `IMG_1022.MOV` shows the narrow upper tower and flared lower portion. The tape lies behind the assembly, so using its tick spacing directly on the nearer housing would overstate the height. A fit of tower corners, feet, board, rim, net and hinge across frames 75, 80, 95 and 124 in `IMG_1025.MOV` gave a 228 mm housing, a 230 mm arch and an approximately 167 mm rim. The fit used a 229 ± 3 mm prior on depth from the overhead reconstruction. It shares that evidence. Rendering at the fitted camera angles showed the rim still appeared several pixels low. The final profile uses 170 mm for the rim and 227.5 mm for the housing. Allow several millimeters for perspective and landmark choices. Compare the blue-lane renders with `IMG_1025.MOV` at 4.13 s and 2.50 s. They omit the opposite lane and loose balls for visibility.
- **Launcher.** The swivel, lever and tapered end use `origin/mechanism-rev3.3` at `25c63da` as a starting point. `IMG_1023.MOV` and the side views support a steeper resting plate near 13°. The earlier revision's loaded ball placement lost a deck-height offset. The working model locates the ball relative to the built seat. Separation at the resting position remains an assumption.
- **Ball and rim.** The apparent ball diameter in `IMG_1017.JPG` is about 26.5 mm using the nearby tape directly. The ball center is nearer the camera. Allowing for parallax gives about 25 mm with roughly 1 mm uncertainty. `IMG_1018.JPG` and `IMG_1019.JPG` show about 58–59 mm across the outer rim and 47–49 mm clear. `IMG_1020.JPG` provides an oblique cross-check. The model uses 59 mm outside and 49 mm inside with roughly 2 mm uncertainty. That leaves 12 mm of radial space around a centered ball at the top plane.

| Dimension in mm | Previous working model | Revised model | Basis |
|---|---:|---:|---|
| Swivel to centered rim | 225.6 | 230 | Overhead fit and side profile |
| Rim top | 153 | 170 | Estimated from side views |
| Black housing height | 206 | 227.5 | Estimated from side views |
| White arch top | 228.6 | 230 | Estimated from side views |
| Loaded ball center | 90.6 | 64.7 | Revised lever and seat geometry |
| Rim above ball center | 62.4 | 105.3 | Difference of heights |
| Hoop opening | 57.6 | 49 | Tape photos |

The two lanes share geometry. The blue-lane recording supplies timing for the simulated red-lane shot. The full base length and width retain nominal listed dimensions of 711.2 × 190.5 mm. Small housing details, the moving stroke and the removable side guards have not all been measured. The [worksheet](measurements.csv) separates both earlier models from the updated one and includes space for direct checks. Decimal places in model outputs describe calculations, not measurement precision.

## Flight and force check

The first 20 usable arcs set a reference time of 361.9 ms. Under gravity alone, the forward speed equals horizontal run divided by time and the upward speed equals rise divided by time plus half of gravity times time. These yield 0.707 m/s forward and 2.066 m/s up, or **2.184 m/s at 71.1°**. The stored velocities stay fixed when the hoop geometry changes. At 1× the ball peaks at 282.3 mm after 210.6 ms, crosses the centered rim on descent after 361.9 ms and clears the full 6 mm band after 373.9 ms. A centered pass is built into this reference.

Running `./launch.sh check-shot --clip-median` instead uses apparent velocities from the fitted video curvature. Those components are 0.739 m/s forward and 2.062 m/s up. They put the ball center **10.9 mm long** at 360.8 ms in this geometry. The sphere clips the far edge as it descends. Even a center within 12 mm at the top plane can hit the band. Differences in perspective, release point, flex and actual outcomes remain unresolved. The 0.94× and 1.06× shots in the video illustrate sensitivity to release energy. The recording does not identify which press corresponds to 1×.

At the **assumed 3 g** mass, the reference has 7.152 mJ of translational energy and 6.551 mN·s of momentum. The assumed 12.4 mm tab drop implies an 8.86 mm ball path and an 8.45 mm lift. Dividing kinetic energy plus the gravitational work by the path gives **0.835 N of mean tangential force on the ball**. For the same velocity, varying the assumed drop from 8.9 to 15.9 mm gives about 1.15 to 0.66 N. The tab force, spring losses, spin, motor torque and extra flex remain unmeasured. The 300 ms manual press and approximately 8 ms return are illustrative and excluded from flight time.

Run `./launch.sh viewer --practice` from the simulator directory and press **L**. Change **Ball mass (g)** while loaded or edit `balls.mass_g` in [product.yaml](../../configs/product.yaml). For per-gram results set it to `null`. The command `./launch.sh check-shot --offset-mm 27.5` reproduces the off-center distance with a stationary target.

## What the clip supports

![Side-view trajectories and timing](ball_flight.png)

The original `ball_traj_vid.mov` has 2,026 video samples over 135.055 s. Its 2,025 consecutive presentation timestamps are spaced by 40 ticks of a 600 Hz clock. The final sample lasts 33 ticks. The file therefore has 15 frames per second through all the launches.

[shot_timing.csv](shot_timing.csv) gives 35 shot windows. Shot numbers start at 1, frame numbers at 0. Each x and y pair is a moving foreground centroid in image pixels for the indicated frame and the next four frames. The origin is the upper left. For each launch, the background was the per-pixel median of 14 nearby frames. Moving components were selected in the flight corridor and weighted by color change. Missing samples are blank. Shots 9 and 18–21 came too close to the top edge for reliable peak fits. They remain in the CSV and the audio summary.

For the other 30 shots, fit x linearly and y quadratically against frame index 0 through 4. Estimate flight time by subtracting the earlier root at y = 92 (resting ball row) from the later root at y = 52 (rim row) and dividing by 15. This estimates a free path to rim height, including a short extrapolation where contact may intervene. It assumes the side view preserves these height references. The median is 361 ms, with the middle half from 358 to 366 ms. The CSV retains extra digits for reproducibility. Camera perspective, exposure blur, and the uncertain separation point limit physical accuracy.

The first 20 accepted fits gave a median of 362 ms. On the final 10 accepted fits the mean absolute difference was 5.5 ms, versus 58.9 ms for the previous simulator's 300 ms. This retrospective comparison uses the same recording and image assumptions. It cannot measure absolute timing error or performance on other rigs.

For an independent timing check, the audio columns mark a sharp peak around each release and the first strong subsequent transient 260–450 ms later. The analysis used 1 ms energy windows above 3.5 kHz. The median gap was 356 ms across all 35 shots. The second sound may come from a rim, backboard, net or another contact. It is not a sensor for the exact rim crossing. No scores or press levels were assigned.

The pressed ball row estimates the orange color centroid from the two lowest positions in the six frames before each fit window. It spans only 1.4 pixels across 35 launches. It measures neither tab deflection nor force. Compare shots 5 and 28 for visibly different arcs, and shot 20 for an out-of-frame peak.

## Next calibration

1. Mark one point on the finger tab, one on the cup and one on the fixed base. Put a ruler in the plane of motion. Film square to that plane with the whole arc visible, preferably at 120 or 240 fps.
2. Measure the tab height at first contact with the stop. Record additional deflection as the first-stop height minus the final pressed height. If force changes but the mark barely moves, record force at that point as well.
3. Start with 10 trials each at light, medium and high extra flex, interleaving them. Keep the ball, yaw and hoop fixed. Log contact, clean passes and misses separately. Repeat with the actual servo and reserve a separate run for validation.
4. Estimate the release position and horizontal and vertical velocity from the scaled free-flight frames for each shot. Fit those values against measured flex. Keep trial-to-trial variation. Check rim-plane distance error, crossing-time error, and make rate on the reserved run. Test the moving hoop afterward.
5. Measure command-to-separation delay separately. The clip only contains hand releases. Validate the motor delay and ball separation before combining them with flight time.

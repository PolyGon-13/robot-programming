# Measured robot facts used by the sim (2026-11-30)

| fact | value | source |
|---|---|---|
| camera | IR left, 848x480, fx 430.2, cx 427.0 (factory 1280x720 scaled 0.6625), 60 Hz | data/detection/speed_20261130_133128_detection/report.md, data/calibration/20261130_115703/report.md |
| mount (IR optical in link2) | lead's applied calibration (horizontal-plane fit): cam_back_x 89.5 mm (±0.8), cam_center_y 0.0 mm (±0.9), cam_yaw 0.53 deg (±0.09), cam_bottom_z 16 mm; optical origin (110.25, 17.50, 28.50) mm. The first report's fit (92.22 / 10.63 / 0.556) was superseded by the lead | servo_core.CAM_* (2026-11-30), lead session |
| joint response | first-order lag tau 0.206 s (0.20-0.22) at 0.25-1.25 Hz, both joints, command rate 10-50 Hz | data/motor_response sine runs 125356 and 133134, fit sim/mujoco/fit_motor_response.py |
| command to /robot_state | old serial setting (10 Hz, publish at next request): 0.163 s pure delay, 9.5 Hz. Current default (state_rate 50, publish_on_receive): 0.064 s, 50 Hz, i.e. 15 ms before the camera bearing | runs 133134 (old), 134628 rx50 |
| command to camera bearing | 0.083 s pure delay after the lag (motion plus image plus detection) | same fit |
| detection | 100 % of in-view frames up to 1.5 rad/s camera turn rate | data/detection/speed_20261130_133128_detection/report.md |
| sim ranges | command delay 0.025-0.055 s, tau 0.15-0.27 s, state 50 Hz with latency 0-0.015 s, camera latency 0.015-0.03 s, joint speed 1.6-2.4 rad/s; MuJoCo replay matches camera delay within 9 ms and the 50 Hz state delay within 6 ms | twolink_rl/measured.py, outputs/suite/validate_actuator_2026-11-30_state50.txt |
| marker pose noise (IR, still) | x 0.06-0.2 mm, y 0.03-0.05 mm, z 0.17-0.19 mm (0.03 % of range) at 0.55 m; sim uses 0.5 mm and 0.1 % (margin) | gap segments of the sine runs (data/motor_response/*_marker.csv) |
| distance scale bias | detector uses the factory intrinsics (fx 649.37 at 1280x720); our calibration gives 638.86, so range reads about +1.6 % long; sim z bias 0.995-1.025 | data/calibration/20261130_115703/report.md, aruco_detection_realsense.py (camera_info K) |

# Robot Programming

![Ubuntu 22.04](https://img.shields.io/badge/Ubuntu-22.04-E95420?logo=ubuntu&logoColor=white)
![ROS 2 Humble](https://img.shields.io/badge/ROS%202-Humble-22314E?logo=ros&logoColor=white)

| IK Demo | RL Demo |
|:---:|:---:|
| [![IK 데모](https://img.youtube.com/vi/Vw0776gwqNg/hqdefault.jpg)](https://youtu.be/Vw0776gwqNg) | [![RL 데모](https://img.youtube.com/vi/roy2sn9BxCY/hqdefault.jpg)](https://youtu.be/roy2sn9BxCY) |

## How to Use

**Build**
```bash
git clone https://github.com/PolyGon-13/robot-programming.git ~/robot-programming
cd ~/robot-programming/polygon
source /opt/ros/humble/setup.bash
sudo apt install -y ros-humble-realsense2-camera
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
```

**Venv**
```bash
cd ~/robot-programming
python3 -m venv --system-site-packages .venv-rerun
.venv-rerun/bin/pip install rerun-sdk
python3 -m venv --system-site-packages .venv-sim
.venv-sim/bin/pip install mujoco
```

**Setup (every terminal)**
```bash
cd ~/robot-programming/polygon
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=51
source install/setup.bash
```

**IK**
```bash
# terminal 1: robot, camera, marker detection, home pose
ros2 launch visual_servo bringup.launch.py

# terminal 2: visual servo + Rerun
ros2 launch visual_servo servo.launch.py

# or, in one terminal with RViz
ros2 launch visual_servo servo_viz.launch.py
```

**RL**
```bash
# terminal 1: robot, camera, marker detection, home pose
ros2 launch visual_servo bringup.launch.py

# terminal 2: RL policy (dry_run:=true publishes to /rl/des_value only)
python3 sim/deploy/rl_node.py

# terminal 3: Rerun
../.venv-rerun/bin/python sim/deploy/rerun_rl.py
```

**MuJoCo sim2sim**
```bash
cd ~/robot-programming/polygon/sim/mujoco
../../../.venv-sim/bin/python run_sim2sim.py --viewer --controllers rl --policy ../deploy/policies/measured_v3_policy.npz
```

## Node Graph

```mermaid
flowchart LR
    cam["realsense2_camera<br/>(D435 IR)"]
    det["aruco_detector<br/>(마커 인식)"]
    servo["servo_node<br/>(추적 · 역기구학)"]
    serial["serial_node<br/>(시리얼 통신)"]
    board[("Arduino<br/>모터")]
    rviz["rviz_viz → RViz"]
    rerun["Rerun"]

    cam -- "/camera/camera/infra1/image_rect_raw<br/>/camera/camera/infra1/camera_info" --> det
    det -- "/aruco_detector/pose" --> servo
    servo -- "/des_value" --> serial
    serial <--> board
    serial -- "/robot_state<br/>/board_target" --> servo

    cam -. "IR 영상" .-> rviz
    cam -. "IR 영상" .-> rerun
    det -. "/aruco_detector/pose_stamped" .-> rviz
    det -. "/aruco_detector/pose_stamped" .-> rerun
    servo -. "/visual_servo/debug" .-> rviz
    servo -. "/visual_servo/debug" .-> rerun
    serial -. "/robot_state" .-> rviz
    serial -. "/robot_state" .-> rerun
```

## Assignment

D435를 단 2자유도 로봇 팔을 이용한 ArUco 마커 비주얼 서보잉

- **중앙 정렬:** 마커가 카메라 화면 중앙에 오도록
- **목표 거리:** 카메라와 마커 사이 거리를 0.2 m로 유지
- **평행 정렬:** 카메라가 마커를 정면에서 보도록

## IK

| 단계 | 방법 |
|---|---|
| 카메라 | IR 영상 사용 (검출 지연 41.6 → 15 ms, 시야각 56° → 89°) |
| 마커 인식 | 꼭짓점 정밀 보정, 두 자세 후보 중 직전과 가까운 쪽 선택 (방향 흔들림 −32 %) |
| 좌표 변환 | 카메라 캘리브레이션, 장착 위치 보정, 영상 지연(28 ms) 보정 |
| 추정·예측 | 알파-베타 필터로 위치·속도 추정, 0.35초 뒤 위치 예측 |
| 역기구학 | 카메라 앞 0.2 m 지점을 가상 링크로 두고 코사인 법칙으로 풀이 |
| 명령 안정화 | 목표 급변 시 스무딩, 출력 이동평균 (꺾임 −70 %, 흔들림 −50 %) |
| 통신 | 10 → 50 Hz, 상태 즉시 전달 (관절 지연 380 → 246 ms) |
| 시각화 | 실시간은 RViz, 기록·분석은 Rerun |

## RL

정책주기 : 10 Hz

**관측값**

| 값 | 차원 |
|---|---|
| 카메라 기준 마커 좌우·상하 위치 | 2 |
| 거리 오차 (마커 거리 − 0.2 m) | 1 |
| 평행 오차 | 1 |
| 마커 검출 여부 | 1 |
| 마커를 놓친 시간 (최대 1초) | 1 |
| 측정한 관절 각도 q1, q2 | 2 |
| 현재 관절 명령 q1, q2 | 2 |

**액션**

관절마다 −1~1 사이 값을 출력하고, 여기에 0.2 rad를 곱한 만큼 관절 명령을 바꿉니다.

**보상 함수**

| 항목 | 내용 |
|---|---|
| 추적 보상 | 마커가 보일 때 중앙(무게 1.0), 거리(2.0), 평행(0.3) 오차가 작을수록 큰 보상 (가우시안 형태) |
| 오차 벌점 | 거리 오차와 중앙 오차의 크기에 비례한 벌점 |
| 놓침 벌점 | 마커가 보이지 않으면 벌점 |
| 명령 벌점 | 액션이 크거나 직전 액션과 많이 다르면 벌점 (급격한 명령 억제) |
| 관절 한계 벌점 | 관절 한계에 가까워지면 벌점 |

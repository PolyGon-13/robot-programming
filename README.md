# robot-programming

한양대학교 로봇프로그래밍 텀프로젝트 1조: D435 카메라를 단 2자유도 로봇 팔이 ArUco 마커를 따라가는 비주얼 서보.

팀원마다 작업을 독립된 폴더로 나눠 두었습니다. 각 폴더는 그 팀원 브랜치의 내용과 commit 기록을 그대로 담고 있습니다.

| 폴더 | 브랜치 | 작업자 | 내용 |
|---|---|---|---|
| [`polygon/`](polygon/) | `polygon` | PolyGon-13 | IK 비주얼 서보, IR 마커 인식, 50 Hz 시리얼, 측정·분석 도구, RViz/Rerun 시각화, 강화학습(Isaac Lab, MuJoCo)과 실물 배포 |
| [`junslk/`](junslk/) | `junslk` | JUNSLK | 중앙·거리·평행 오차 분산 목표, 타이밍 보정, 마커 후보 선택 개선 |
| [`ljhhho/`](ljhhho/) | `jh` | LJHHHo | `twolink_servo`: 마커 정면 추종 비주얼 서보와 시뮬레이션 |

## 빌드

폴더마다 같은 이름의 ROS 2 패키지가 있으므로, 저장소 루트가 아니라 **사용할 폴더 안에서** 빌드합니다.

```bash
cd ~/robot-programming/polygon        # 또는 junslk, ljhhho
source /opt/ros/humble/setup.bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
source install/setup.bash
```

실행 방법은 각 폴더의 `README.md`를 참고하세요.

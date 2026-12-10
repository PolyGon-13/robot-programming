#!/bin/bash
set -u
cd "$(dirname "$0")/.."
QUEUE=${QUEUE:-outputs/sweep/queue.txt}
DEADLINE=${DEADLINE:-08:20}
WAIT_PID=${WAIT_PID:-}
PY=~/miniconda3/envs/isaacsim/bin/python
if [ -n "$WAIT_PID" ]; then while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done; fi
while true; do
  now=$(date +%H:%M)
  if [[ "$now" > "$DEADLINE" && "$now" < "12:00" ]]; then echo "=== $now deadline reached"; break; fi
  line=$(grep -v '^\s*#' "$QUEUE" | grep -v '^\s*$' | head -n 1)
  if [ -z "$line" ]; then sleep 60; continue; fi
  grep -vxF "$line" "$QUEUE" > "$QUEUE.tmp"; mv "$QUEUE.tmp" "$QUEUE"
  read -r name iters overrides <<< "$line"
  BASE_RUN=2026-11-27_15-01-11_dist2_smooth_actrand; BASE_CKPT=model_2999.pt
  RESUME="--resume --load_run $BASE_RUN --checkpoint $BASE_CKPT"; EVERY=100
  case " $overrides " in *" --noresume "*) RESUME=""; EVERY=250; overrides=$(echo " $overrides " | sed 's/ --noresume / /');; esac
  base=$(echo " $overrides " | grep -oE ' BASE=[^ ]+' | sed 's/ BASE=//')
  if [ -n "$base" ]; then RESUME="--resume --load_run ${base%%:*} --checkpoint ${base##*:}"; overrides=$(echo " $overrides " | sed -E 's/ BASE=[^ ]+//'); fi
  ENVS=$(echo " $overrides " | grep -oE ' CAPS_[A-Z]+=[^ ]+' | tr '\n' ' ')
  overrides=$(echo " $overrides " | sed -E 's/ CAPS_[A-Z]+=[^ ]+//g')
  while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 30; done
  echo "=== $(date +%H:%M) train $name ($iters it) $overrides $RESUME $ENVS"
  systemd-inhibit --what=idle:sleep:handle-lid-switch --mode=block --who=rl-overnight --why="twolink $name" \
    env $ENVS timeout 2h $PY scripts/train.py --headless --num_envs 4096 --max_iterations "$iters" --seed 1 \
    --run_name "sw_$name" $RESUME $overrides > "outputs/train/sweep_$name.log" 2>&1
  RUN=$(ls -d logs/rsl_rl/twolink_marker_track/*_sw_"$name" 2>/dev/null | tail -1)
  if [ -z "$RUN" ] || [ -z "$(ls "$RUN"/model_*.pt 2>/dev/null)" ]; then echo "no checkpoints for $name"; continue; fi
  echo "=== $(date +%H:%M) score $name"
  python3 mujoco/score_checkpoints.py --run "$RUN" --every "$EVERY" --out "outputs/sweep/$name" | tail -n 40
  echo "$line" >> "$QUEUE.done"
done
echo "=== $(date +%H:%M) queue runner stopped"

#!/bin/bash
cd /home/polygon/robot-programming/sim/mujoco
npz=$1; out=$2
timeout 1500 python3 eval_suite.py --policy $npz --seeds ${SEEDS:-12} --seed_offset ${OFFSET:-0} --workers 8 --rl_hold_after 0.3 --out $out >/dev/null 2>&1
python3 -c "
import json,sys; s=json.load(open('$out'))['results']['summary/rl']
print('$(basename $(dirname $(dirname $npz)))/$(basename $npz) score %.3f eth %.3f ed %.2f dq %.5f refind %.3f vis %.3f static %.2f/%.1f'%(s['mean_abs_e_theta_deg']+s['mean_abs_e_d_mm']/20,s['mean_abs_e_theta_deg'],s['mean_abs_e_d_mm'],s['mean_dq_cmd'],s['mean_vis_after_lost'],s['mean_visible'],s['static_e_theta_deg'],s['static_e_d_mm']))"

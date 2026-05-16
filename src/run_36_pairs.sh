#!/bin/bash
set -e
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate proagent
cd "$(dirname "$0")"

ALGS="ProAgent SP PBT FCP MEP COLE"
LAYOUTS="cramped_room asymmetric_advantages coordination_ring forced_coordination counter_circuit"
GPT_ARGS="--gpt_model gpt-3.5-turbo --prompt_level l2-ap --retrival_method recent_k --K 1"

for layout in $LAYOUTS; do
  for p0 in $ALGS; do
    for p1 in $ALGS; do
      EXTRA=""
      if [ "$p0" = "ProAgent" ] || [ "$p1" = "ProAgent" ]; then
        EXTRA="$GPT_ARGS"
      fi
      echo "========== $layout | $p0 vs $p1 =========="
      python main.py --layout "$layout" --p0 "$p0" --p1 "$p1" \
        --horizon 400 --episode 5 $EXTRA
    done
  done
done

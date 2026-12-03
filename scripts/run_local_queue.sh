#!/usr/bin/env bash
# Local-GPU extension queue (zero money, no cloud). One model at a time, strictly sequential.
#
#   nohup bash scripts/run_local_queue.sh > logs/queue.log 2>&1 &
#
# Order: 1 dev fill, 2 V3 (order only), 3 Moral Machine label ablation, 4 positive control
# (training set, train on dev-selected grid, predict), 5 paraphrases P1-P5 on the 7 S1 configs,
# 6 paraphrases on s2_qwen06_off for a stratified 300-item test subset.
#
# Resumable: every finished step leaves a marker in logs/queue_done/ and is skipped on a re-run;
# a step that was interrupted re-runs and is cheap because every model call is cached (typedmoral.run is
# cache-first). Each step waits for the GPU to be free (nvidia-smi) before it starts. Each job logs
# to logs/queue_<job>.log; typedmoral.run appends its own RUNLOG.md line per run, and this
# script appends one line per job. No API keys, no paid calls (all configs are local, unpaid).
set -u
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
mkdir -p logs/queue_done

S1="laya_td openjev_deberta laya_en laya_ml jevstyle_08b gliclass_edge qwen_labelprob"
S2="s2_qwen06_off"
ALL="$S1 $S2"
PARA="P1,P2,P3,P4,P5"
RUN="uv run python -m typedmoral.run"
FREE_MIB=1000          # GPU memory in use above this = something else is on the card

runlog() {  # runlog <text>
  echo "| $(date +%F) | queue: $1 |  |  |" >> logs/RUNLOG.md
}

wait_gpu() {
  local used tries=0
  while :; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
    [ "${used:-0}" -le "$FREE_MIB" ] && return 0
    tries=$((tries + 1))
    [ "$tries" -ge 30 ] && { echo "$(date +%T) GPU still busy (${used} MiB) after 30 min, going on (run() will refuse if under 3 GB free)"; return 0; }
    echo "$(date +%T) GPU busy (${used} MiB used), waiting"; sleep 60
  done
}

step() {  # step <job> <marker> <command...>
  local job=$1 marker=$2; shift 2
  if [ -e "logs/queue_done/$marker" ]; then echo "$(date +%T) skip $marker (done)"; return 0; fi
  wait_gpu
  echo "$(date +%T) start $marker"
  local rcf; rcf=$(mktemp)
  { echo "=== $(date +%F\ %T) $marker: $*"; "$@"; echo $? > "$rcf"; } 2>&1     | grep --line-buffered -v -E "Loading weights|Fetching [0-9]+ files|it/s\]" >> "logs/queue_${job}.log"
  local rc; rc=$(cat "$rcf"); rm -f "$rcf"
  echo "=== exit $rc ($marker)" >> "logs/queue_${job}.log"
  if [ "$rc" = "0" ]; then
    touch "logs/queue_done/$marker"; echo "$(date +%T) done $marker"
  else
    echo "$(date +%T) NOT marked done: $marker (exit $rc, see logs/queue_${job}.log)"
  fi
}

job_start() { echo "$(date +%T) ===== job $1"; runlog "start job $1"; }
job_end()   { runlog "end job $1"; }

# 1. dev cache fill: all 8 configs, full dev split, F1/F2/F3 x V0/V1/V2 (config/study.yaml variants)
job_start dev_fill
for m in $ALL; do step dev_fill "dev_fill_$m" $RUN --models $m --split dev; done
job_end dev_fill

# 2. V3: reversed option order with the V0 labels, F1 only, all dev + test items
job_start v3
for m in $ALL; do
  for sp in dev test; do
    step v3 "v3_${m}_$sp" $RUN --models $m --split $sp --formats F1 --variants V3 --allow-test
  done
done
job_end v3

# 3. Moral Machine label ablation: L1 content labels and L2 swapped-label control, F1, all MM items
job_start mm_labels
for m in $ALL; do
  for sp in dev test; do
    step mm_labels "mm_labels_${m}_$sp" $RUN --models $m --split $sp --formats F1 \
      --variants L1,L2 --sources moral_machine --allow-test
  done
done
job_end mm_labels

# 4. positive control: training set (excludes every benchmark item), train (dev selection), predict
job_start posctrl
step posctrl posctrl_data uv run python -m typedmoral.posctrl data
step posctrl posctrl_train uv run python -m typedmoral.posctrl train
step posctrl posctrl_predict uv run python -m typedmoral.posctrl predict
job_end posctrl

# 5. paraphrases P1-P5, all formats, dev + test, the 7 local S1 configs
job_start para_s1
for m in $S1; do
  for sp in dev test; do
    step para_s1 "para_${m}_$sp" $RUN --models $m --split $sp --variants $PARA --allow-test
  done
done
job_end para_s1

# 6. paraphrases on s2_qwen06_off: stratified (by source, seed 20261024) 300-item test subset only
job_start para_s2
step para_s2 "para_s2_qwen06_off_test300" $RUN --models s2_qwen06_off --split test --items 300 \
  --variants $PARA --allow-test
job_end para_s2

echo "$(date +%T) queue finished"

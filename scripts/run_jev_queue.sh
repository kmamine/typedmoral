#!/usr/bin/env bash
# Full protocol on Jev 1.14 through OpenRouter (config key jev_114, 3 draws per prompt), the same
# steps as Mammoth-27B and the d3 models (scripts/run_d3_queue.sh):
#   1 pilot: 50 dev items, F1/F2/F3 x V0/V1/V2, 3 draws; the mean run-to-run spread must be at
#     most 0.05 (specs.md 8.5; scripts/draw_agreement.py), else the queue stops: Jev then needs
#     5 draws, which is the owner's call
#   2 core grid: dev and test, F1/F2/F3 x V0/V1/V2
#   3 V3 (order only), F1, dev and test
#   4 Moral Machine label ablation L1/L2, F1, dev and test
#   5 paraphrases P1-P5, F1/F2/F3, dev and test
#   6 memorisation S1, F1, test, without Moral Machine
# Paid: about $0.000015 per call, about 146,000 calls. At most 8 requests at once. The key comes
# from .env (OPENROUTER_API_KEY) through scripts/run_with_env.py and is never printed.
#
#   setsid nohup bash scripts/run_jev_queue.sh > logs/jev_queue.log 2>&1 < /dev/null &
#
# Resumable: finished steps leave a marker in logs/jev_done/; every draw is cached, so a re-run
# only asks for what is missing. A failed step stops the queue.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/.conda/envs/typedmoral_kma/bin/python}
export PYTHONPATH=src PYTHONIOENCODING=utf-8
RUN="$PY scripts/run_with_env.py .env --models jev_114 --allow-paid --workers 8"
PARA="P1,P2,P3,P4,P5"
mkdir -p logs/jev_done

say() { echo "$(date '+%F %T') $*"; }
runlog() { echo "| $(date +%F) | jev queue: $1 |  |  |" >> logs/RUNLOG.md; }

step() {  # step <marker> <command...>
  local marker=$1; shift
  if [ -e "logs/jev_done/$marker" ]; then say "skip $marker (done)"; return 0; fi
  say "start $marker"
  "$@"
  local rc=$?
  if [ "$rc" = 0 ]; then touch "logs/jev_done/$marker"; say "done $marker"; return 0; fi
  say "FAILED $marker (exit $rc)"; runlog "stopped at $marker (exit $rc)"; exit 1
}

say "queue start"; runlog "start (Jev 1.14 through OpenRouter, full protocol)"
step pilot  $RUN --split dev --items 50
step draws  $PY scripts/draw_agreement.py jev_114 --draws 3 --max-mean-diff 0.05
step dev    $RUN --split dev
step test   $RUN --split test --allow-test
for sp in dev test; do
  step "v3_$sp"        $RUN --split $sp --formats F1 --variants V3 --allow-test
  step "mm_labels_$sp" $RUN --split $sp --formats F1 --variants L1,L2 --sources moral_machine --allow-test
  step "para_$sp"      $RUN --split $sp --variants $PARA --allow-test
done
step s1_test $RUN --split test --formats F1 --variants S1 --allow-test \
  --sources moralexceptqa,moca,scruples_anecdotes,scruples_dilemmas
say "queue finished"; runlog "finished"

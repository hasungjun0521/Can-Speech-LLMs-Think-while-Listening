#!/bin/bash
# live status:  tmux attach -t twl   (detach: Ctrl-b d)
cd /home/DLApplication/jun/twl
while true; do clear; date; cat logs/pipeline_jobs.txt; echo
  squeue -u $USER -o "%.6i %.16j %.8T %.10M %.4C %.5m %.18b %R"; echo
  printf "rewrite rows: %s\n" "$(cat data/cot_rewritten.jsonl.shard* 2>/dev/null | wc -l)"
  printf "s3 chunks: %s\n" "$(ls data/train/*.json 2>/dev/null | wc -l)"
  for f in $(ls -t logs/slurm_*.out 2>/dev/null | head -3); do echo "== $f"; tail -n 3 $f | cut -c1-200; done
  sleep 30; done

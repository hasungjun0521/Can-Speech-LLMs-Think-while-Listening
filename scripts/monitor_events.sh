#!/bin/bash
# Emits one line per pipeline event: job state changes, dependency stalls, error lines in logs.
cd /home/DLApplication/jun/twl
declare -A last
first=1  # the first pass only records the current state (no events on re-arm)
seen_err=/tmp/claude-1008/twl_seen_errors.txt; touch $seen_err
while true; do
  while read -r id name state reason; do
    key="$state $reason"
    if [ "${last[$id]}" != "$key" ]; then
      [ -z "$first" ] && echo "JOB $id $name -> $state $reason"
      last[$id]="$key"
    fi
  done < <(squeue -u $USER -h -o "%i %j %T %R" 2>/dev/null | grep " twl_")
  # jobs that left the queue: report final state once
  for id in "${!last[@]}"; do
    if ! squeue -j $id -h 2>/dev/null | grep -q .; then
      st=$(sacct -j $id -X -n -o State,ExitCode 2>/dev/null | head -1 | xargs)
      echo "JOB $id FINISHED: $st"; unset last[$id]
    fi
  done
  for f in $(ls -t logs/slurm_*.out 2>/dev/null | head -4); do
    grep -n -E "Traceback|Error|error:|rc=[1-9]|Killed|OOM|out of memory|nan loss|DependencyNeverSatisfied" "$f" 2>/dev/null \
      | grep -v -i -E "warn|deprecat" | while read -r l; do
        k="$f:${l%%:*}"; grep -qxF "$k" $seen_err || { echo "$k" >> $seen_err; echo "LOGERR $f: ${l:0:220}"; }
      done
  done
  first=
  sleep 60
done

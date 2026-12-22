#!/usr/bin/env bash
# Follow a running bpe_experiments.sh and print one line per event worth acting on:
#   "== ..."            an experiment started (progress)
#   "-> FAILED / TIMEOUT / MEMGUARD", "SKIP", "VERIFY FAILED", "ERROR", "Interrupted"
#   "LOW MEMORY ..."    MemAvailable under WARN_GB (once, until it recovers)
#   "FINISHED ..."      the runner wrote "Done." and exited
#   "RUNNER STOPPED ..." the runner exited without finishing (crash, kill, reboot)
# Exits after FINISHED or RUNNER STOPPED. Meant for Claude's Monitor tool, or a terminal.
#
#   bash scripts/watch_experiments.sh [OUT]      (OUT defaults to results/bpe_experiments)

OUT="${1:-${OUT:-results/bpe_experiments}}"
LOG="$OUT/experiments.log"
PIDFILE="$OUT/runner.pid"
WARN_GB="${WARN_GB:-20}"
INTERVAL="${INTERVAL:-10}"
PATTERN='== |-> (FAILED|TIMEOUT|MEMGUARD)|SKIP|VERIFY FAILED|ERROR|Interrupted'

lines() { [[ -f "$LOG" ]] && wc -l < "$LOG" || echo 0; }
seen=$(lines)
low=0
echo "watching $LOG (runner pid $(cat "$PIDFILE" 2>/dev/null || echo '?'), $seen lines so far)"
while true; do
  total=$(lines)
  if ((total > seen)); then
    sed -n "$((seen + 1)),${total}p" "$LOG" | grep -E -e "$PATTERN"
    seen=$total
  fi
  avail=$(awk '/^MemAvailable:/ { print int($2 / 1024 / 1024) }' /proc/meminfo)
  if ((avail < WARN_GB && !low)); then echo "LOW MEMORY: ${avail} GiB available"; low=1
  elif ((avail > WARN_GB + 10)); then low=0; fi
  pid=$(cat "$PIDFILE" 2>/dev/null)
  if [[ -z "$pid" ]] || ! kill -0 "$pid" 2>/dev/null; then
    sleep 2
    total=$(lines)
    ((total > seen)) && sed -n "$((seen + 1)),${total}p" "$LOG" | grep -E -e "$PATTERN"
    if tail -n 1 "$LOG" 2>/dev/null | grep -q 'Done\.'; then
      echo "FINISHED: all experiments done ($(grep -cE -e '-> (FAILED|TIMEOUT|MEMGUARD)' "$LOG") problem runs in the log)"
    else
      echo "RUNNER STOPPED without finishing. Last log line: $(tail -n 1 "$LOG" 2>/dev/null)"
    fi
    exit 0
  fi
  sleep "$INTERVAL"
done

#!/usr/bin/env bash
# MLDEx - Suspend the campaign if the CPU gets hot; resume when it cools
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

set -uo pipefail
PID="${1:?usage: thermal_guard.sh <pid> [hot_C] [cool_C]}"
HOT="${2:-88}"
COOL="${3:-82}"
LOG="${THERMAL_LOG:-/tmp/gb1/logs/thermal.log}"
mkdir -p "$(dirname "$LOG")"

# The guard MUST NOT be in the group it suspends. It stops the target's whole process
# group, and if it is a member of that group it stops itself with the same signal -- and
# then nothing is left running to send SIGCONT, so the campaign is frozen for good. That
# is not hypothetical: launching this as a plain background child of the campaign script
# put it in the campaign's group and froze a run for fifty minutes with no log line, since
# the kill lands before the echo that would have recorded it. Launch it with `setsid`.
TARGET_PGID=$(ps -o pgid= -p "$PID" 2>/dev/null | tr -d ' ')
SELF_PGID=$(ps -o pgid= -p $$ | tr -d ' ')
if [ -z "$TARGET_PGID" ]; then
  echo "[thermal] pid $PID has no process group; refusing to guard" >>"$LOG"; exit 1
fi
if [ "$TARGET_PGID" = "$SELF_PGID" ]; then
  echo "[thermal] REFUSING: guard is in the group it would suspend (pgid $SELF_PGID)." \
       "Launch with: setsid bash thermal_guard.sh $PID $HOT $COOL &" >>"$LOG"
  exit 2
fi

temp() {
  # AMD Tctl via lm-sensors; fall back to the hottest thermal zone in sysfs.
  local t
  t=$(sensors 2>/dev/null | awk '/Tctl/ {gsub(/[+°C]/,"",$2); print int($2); exit}')
  if [ -z "${t:-}" ]; then
    t=$(cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null | sort -rn | head -1)
    [ -n "${t:-}" ] && t=$((t / 1000))
  fi
  echo "${t:-0}"
}

echo "[thermal] guarding pid $PID, suspend >${HOT}C, resume <${COOL}C  $(date -Is)" >>"$LOG"
paused=0
while kill -0 "$PID" 2>/dev/null; do
  t=$(temp)
  if [ "$paused" -eq 0 ] && [ "$t" -ge "$HOT" ]; then
    # Log BEFORE signalling. If the kill ever lands on this shell the echo after it never
    # runs, and the freeze leaves no trace of its cause.
    echo "[thermal] ${t}C >= ${HOT}C -- suspending pgid ${TARGET_PGID} $(date -Is)" >>"$LOG"
    kill -STOP -- -"$TARGET_PGID" 2>/dev/null && paused=1
  elif [ "$paused" -eq 1 ] && [ "$t" -le "$COOL" ]; then
    echo "[thermal] ${t}C <= ${COOL}C -- resuming pgid ${TARGET_PGID} $(date -Is)" >>"$LOG"
    kill -CONT -- -"$TARGET_PGID" 2>/dev/null && paused=0
  fi
  # Sample faster than the die can heat. At full load 20 s was long enough for a spike to
  # pass unseen; 5 s costs nothing and bounds the overshoot.
  sleep 5
done
echo "[thermal] pid $PID gone; guard exiting $(date -Is)" >>"$LOG"

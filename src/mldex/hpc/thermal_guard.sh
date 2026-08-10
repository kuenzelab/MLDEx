#!/usr/bin/env bash
# Suspend the campaign if the CPU gets hot; resume when it cools.
#
# A long CPU-saturating sweep on a workstation is a thermal load, not just a compute one.
# This does not throttle by guessing a safe worker count -- it measures the die temperature
# and stops the work outright above HOT, resuming below COOL. SIGSTOP/SIGCONT are used
# rather than kill: the campaign keeps its process state and its in-flight chunk, so a
# thermal pause costs seconds of wall-clock and nothing else.
#
#   HOT/COOL default to 88/82 C, sampled every 5 s.
#
#   PICK THESE FROM THE CHIP, NOT FROM A ROUND NUMBER. The first version used 83/75 with a
#   comment that AMD throttles near 95 C. That is wrong for the workstation this runs on: a
#   Ryzen 9 5900X has a 90 C limit and sits at 80-85 C under any sustained all-core load, so
#   83 C is inside its normal operating band. The guard fired constantly and the campaign
#   spent 83.5% of its wall-clock suspended -- a six-fold slowdown that looked like slow
#   code. 88 C leaves 2 C below the point where the CPU clocks itself down, which is the
#   real protection; this guard is the second line, for a runaway, not the primary throttle.
#
#   The primary throttle is the WORKER COUNT, which sets package power. Lower it if the die
#   sits near HOT continuously; do not lower HOT below the chip's normal loaded temperature,
#   or the guard converts a thermal margin into a throughput loss.
#
#   bash src/mldex/hpc/thermal_guard.sh <pid> [hot] [cool]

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

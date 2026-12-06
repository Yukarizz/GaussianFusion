#!/bin/bash
# Watchdog for a multi-hour run: restart from the last epoch checkpoint if the
# trainer dies or stops writing to rank0.log for THRESH minutes.
#
# The stall it guards against is a known one on this box: the process stays
# alive, the log stops, CPU sits at 100% (hit on run_tri_fres epoch 3 and
# run_tri_calib epoch 2).  Killing and resuming is the only recovery, and with
# 30 epochs the run has to survive it unattended.
SAVE=${SAVE:-save/run_scratch_hyp035}
CFG=${CFG:-configs/train/train-m3svd-tri-hyp035-e30.yaml}
THRESH=${THRESH:-25}
LOG=$SAVE/rank0.log

stamp () { date '+%m-%d %H:%M:%S'; }

relaunch () {
  echo "[watch] $(stamp) $1"
  pkill -f "train.py --config $CFG" 2>/dev/null
  sleep 20
  last=$(ls "$SAVE"/epoch_*.pth 2>/dev/null | sed 's/.*epoch_//;s/\.pth$//' | sort -n | tail -1)
  if [ -z "$last" ]; then
    echo "[watch] $(stamp) no epoch checkpoint yet -- restarting from scratch"
    CFG=$CFG SAVE=$SAVE BATCH=${BATCH:-1} setsid nohup bash scripts/run_scratch.sh >> "$SAVE/launcher.log" 2>&1 < /dev/null &
    return 0
  fi
  echo "[watch] $(stamp) resume from epoch $last"
  CFG=$CFG SAVE=$SAVE BATCH=${BATCH:-1} RESUME="$SAVE/epoch_$last.pth" \
    setsid nohup bash scripts/run_scratch.sh >> "$SAVE/launcher.log" 2>&1 < /dev/null &
  return 0
}

echo "[watch] $(stamp) watching $SAVE (cfg $CFG), silence threshold ${THRESH}min"
while true; do
  sleep 300
  if grep -q 'Training complete' "$SAVE/log.txt" 2>/dev/null; then
    echo "[watch] $(stamp) training complete"; break
  fi
  n=$(pgrep -fc "train.py --config $CFG" 2>/dev/null || true)
  if [ "${n:-0}" -eq 0 ]; then
    relaunch "no trainer alive"
    continue
  fi
  if [ -f "$LOG" ]; then
    age=$(( ( $(date +%s) - $(stat -c %Y "$LOG") ) / 60 ))
    if [ "$age" -gt "$THRESH" ]; then
      relaunch "log silent for ${age}min"
    fi
  fi
done

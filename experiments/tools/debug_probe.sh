#!/usr/bin/env bash
# Debug the card-usability probe used by launch_adaptive.sh
ME=$(id -un)
echo "ME=$ME"

is_ours() {
  local p=$1 u c
  u=$(ps -o user= -p "$p" 2>/dev/null | tr -d ' ')
  [ "$u" != "$ME" ] && return 1
  c=$(ps -o cmd= -p "$p" 2>/dev/null)
  case "$c" in
    *train.py*|*torchrun*) return 0 ;;
  esac
  return 1
}

others_mb() {
  local i=$1 p m total=0
  for p in $(nvidia-smi -i "$i" --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
    if is_ours "$p"; then
      echo "    pid $p: OURS ($(ps -o cmd= -p $p 2>/dev/null | head -c 60))"
      continue
    fi
    m=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null \
        | awk -F, -v P="$p" '$1+0==P+0 {gsub(/[^0-9]/,"",$2); print $2}')
    echo "    pid $p: OTHER ${m:-?} MiB"
    total=$((total + ${m:-0}))
  done
  echo "  -> others_mb($i) = $total"
}

for i in 0 1 2; do
  echo "== card $i =="
  others_mb "$i"
done

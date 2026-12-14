#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="${1:-/home/xia/code/chess/output/local-sf-pipeline}"
STATE_DIR="$BASE_DIR/state"
PKG_DIR="$BASE_DIR/packages"
WORK_DIR="$BASE_DIR/work"

echo "=== User Systemd Unit ==="
systemctl --user status neurochess-local-sf.service --no-pager 2>/dev/null | head -n 8 || echo "(unit not running or unavailable)"

echo ""
echo "=== Local Pipeline Processes ==="
ps -eo pid,pcpu,pmem,etime,comm,args | grep -E "local_sf_pipeline\.py|sf18_labeler|zstd -dc" | grep -v grep || echo "No active pipeline processes."

echo ""
echo "=== Power & Thermal State ==="
prof="$(powerprofilesctl get 2>/dev/null || echo unknown)"
msr_pl1="$(cat /sys/class/powercap/intel-rapl:0/constraint_0_power_limit_uw 2>/dev/null || echo 0)"
msr_pl2="$(cat /sys/class/powercap/intel-rapl:0/constraint_1_power_limit_uw 2>/dev/null || echo 0)"
mmio_pl1="$(cat /sys/class/powercap/intel-rapl-mmio:0/constraint_0_power_limit_uw 2>/dev/null || echo 0)"
mmio_pl2="$(cat /sys/class/powercap/intel-rapl-mmio:0/constraint_1_power_limit_uw 2>/dev/null || echo 0)"
pkg_t="$(cat /sys/class/thermal/thermal_zone7/temp 2>/dev/null || echo 0)"
printf "Profile: %s | MSR PL1/PL2: %dW/%dW | MMIO PL1/PL2: %dW/%dW | Pkg Temp: %.1fC\n" \
  "$prof" "$((msr_pl1/1000000))" "$((msr_pl2/1000000))" "$((mmio_pl1/1000000))" "$((mmio_pl2/1000000))" "$(awk -v t="$pkg_t" 'BEGIN{printf "%.1f", t/1000.0}')"

echo ""
echo "=== Live Batch Status ==="
if [[ -f "$STATE_DIR/live_local.json" ]]; then
  cat "$STATE_DIR/live_local.json"
else
  echo "(no live_local.json yet)"
fi

echo ""
echo "=== Committed Packages (INDEX.json) ==="
if [[ -f "$PKG_DIR/INDEX.json" ]]; then
  /home/xia/code/chess/.venv/bin/python -c "
import json, sys
d = json.load(open('$PKG_DIR/INDEX.json'))
print(f\"total_batches={d.get('total_batches',0)} total_rows={d.get('total_rows',0):,} total_packed_mib={d.get('total_packed_bytes',0)/1048576:.2f}\")
for k, v in d.get('batches', {}).items():
    print(f\"  - {k}: rows={v.get('rows',0):,} packed_mib={v.get('packed_bytes',0)/1048576:.2f} time={v.get('elapsed_seconds',0)}s month={v.get('provenance',{}).get('month','')}\")
"
else
  echo "(no committed batches yet)"
fi

echo ""
echo "=== Disk Usage & Zero Raw Check ==="
du -sh "$BASE_DIR" 2>/dev/null || true
echo "pgn/pgn.zst count: $(find "$BASE_DIR" -type f \( -name '*.pgn' -o -name '*.pgn.zst' \) 2>/dev/null | wc -l)"
echo "active temp npy count: $(find "$WORK_DIR" -type f -name '*.npy' 2>/dev/null | wc -l)"

echo ""
echo "=== Recent Pipeline Log ==="
if [[ -f "$STATE_DIR/pipeline.log" ]]; then
  tail -n 15 "$STATE_DIR/pipeline.log"
else
  echo "(no pipeline.log yet)"
fi

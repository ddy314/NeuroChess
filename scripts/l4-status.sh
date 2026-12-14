#!/usr/bin/env bash
set -eu
colab --config /tmp/colab-l4-session.json exec -s l4 --timeout 15 <<'PY'
def show_bt6_status():
    import json, time
    from pathlib import Path
    root = Path('/content/drive/MyDrive/chess/datasets/bt6-mistakes-v1')
    s = json.loads((root / 'status.json').read_text())
    catalog = root / 'catalog.json'
    packs = json.loads(catalog.read_text())['shards'] if catalog.exists() else []
    print(f"本轮已标注 {s['kept_total']:,} 条 ｜ 云盘累计 {sum(p['rows'] for p in packs):,} 条（{len(packs)} 包）")
    print(f"本轮扫描 {s['scanned_total']:,} 个局面 ｜ 平均 {s['kept_rows_per_sec']:.1f} 条/秒 ｜ 状态更新于 {time.time()-s['updated_at']:.0f} 秒前")
show_bt6_status()
del show_bt6_status
PY

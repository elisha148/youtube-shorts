"""Print each clip's re-timed caption cards so edge quality can be judged."""
import json
import sys
from pathlib import Path

stage = Path(sys.argv[1])
clips = json.loads((stage / "moments.json").read_text(encoding="utf-8"))["clips"]
for i, c in enumerate(clips, 1):
    cap = stage / "_work" / f"short_{i:02d}_captions.json"
    print(f"=== short_{i:02d}  abs {c['start']:.1f}-{c['end']:.1f}  ({c['end'] - c['start']:.1f}s)")
    if not cap.is_file():
        print("   (no caption cache)")
        continue
    data = json.loads(cap.read_text(encoding="utf-8"))
    cards = data if isinstance(data, list) else (
        data.get("segments") or data.get("cards") or data.get("sentences") or [])
    if cards:
        keys = sorted(cards[0].keys())
        print(f"   keys: {keys}")
    for s in cards:
        a = s.get("start")
        b = s.get("end")
        print(f"   {a:7.2f}-{b:7.2f}  {s.get('text', '')}")
    if cards:
        last_end = cards[-1]["end"]
        print(f"   -> last card ends {last_end:.2f}; clip length {c['end'] - c['start']:.2f}; "
              f"tail {c['end'] - c['start'] - last_end if last_end < 1000 else c['end'] - last_end:.2f}s")
    print()

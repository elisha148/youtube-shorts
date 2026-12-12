"""Print picks, caption words and music plans for one staged sermon folder."""
import json
import sys
from pathlib import Path

stage = Path(sys.argv[1])
clips = json.loads((stage / "moments.json").read_text(encoding="utf-8"))["clips"]
for i, c in enumerate(clips, 1):
    print(f"=== short_{i:02d}  {c['start']:.1f}-{c['end']:.1f}  score {c.get('score')}")
    for k in ("title_te", "title", "hook", "reason", "reasoning", "summary", "verse",
              "scripture", "why"):
        if c.get(k):
            print(f"  {k}: {c[k]}")
    cap = stage / "_work" / f"short_{i:02d}_captions.json"
    if cap.is_file():
        data = json.loads(cap.read_text(encoding="utf-8"))
        segs = data if isinstance(data, list) else (
            data.get("segments") or data.get("cards") or data.get("sentences") or [])
        print("  WORDS:", " ".join(s.get("text", "") for s in segs))
    plan = stage / "_work" / f"short_{i:02d}_music.json"
    if plan.is_file():
        p = json.loads(plan.read_text(encoding="utf-8"))
        print("  music:", p.get("mood"), p.get("key"), p.get("bpm"), p.get("intensity"))
    print()

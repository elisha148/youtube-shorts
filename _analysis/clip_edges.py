"""Show transcript segments around each pick's start and end to check sentence edges."""
import json
import sys
from pathlib import Path

stage = Path(sys.argv[1])
clips = json.loads((stage / "moments.json").read_text(encoding="utf-8"))["clips"]
data = json.loads((stage / "transcript.json").read_text(encoding="utf-8"))
segs = data if isinstance(data, list) else data.get("segments", [])
segs = sorted(segs, key=lambda s: s["start"])


def fmt(t):
    return f"{int(t // 60):02d}:{t % 60:05.1f}"


for i, c in enumerate(clips, 1):
    print(f"=== short_{i:02d}  {fmt(c['start'])} - {fmt(c['end'])}")
    for edge, when in (("START", c["start"]), ("END", c["end"])):
        print(f"  -- {edge} {fmt(when)}")
        for s in segs:
            if s["end"] >= when - 8 and s["start"] <= when + 12:
                mark = "<<" if abs(s["end"] - when) < 0.3 or abs(s["start"] - when) < 0.3 else "  "
                print(f"   {mark} {fmt(s['start'])}-{fmt(s['end'])}  {s['text']}")
    print()

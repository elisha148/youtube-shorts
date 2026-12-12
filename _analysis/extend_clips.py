"""Move clip ends onto real sentence closes, then clear the caches those clips depend on.

Nothing is deleted: superseded finals, caption caches and beds are moved into a dated
_previous folder so the re-run regenerates them for the new ranges.

Usage: py -3.11 extend_clips.py <G_folder> <stage_folder> <clip>=<new_end> ...
"""
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

g_folder = Path(sys.argv[1])
stage = Path(sys.argv[2])
changes = {}
for item in sys.argv[3:]:
    clip, _, end = item.partition("=")
    changes[int(clip)] = float(end)

stamp = datetime.now().strftime("%Y%m%d_%H%M") + "_sentence-ends"
prev_final = g_folder / "_previous" / stamp
prev_work = stage / "_work" / "_previous" / stamp
prev_final.mkdir(parents=True, exist_ok=True)
prev_work.mkdir(parents=True, exist_ok=True)

moments_path = g_folder / "moments.json"
moments = json.loads(moments_path.read_text(encoding="utf-8"))
for index, new_end in changes.items():
    clip = moments["clips"][index - 1]
    old_end = clip["end"]
    clip["end"] = new_end
    clip["duration"] = round(new_end - clip["start"], 2)
    clip.setdefault("edits", []).append(
        {"when": stamp, "field": "end", "from": old_end, "to": new_end,
         "why": "extended to the sentence close found by re-transcribing the tail"})
    print(f"short_{index:02d}: end {old_end:.1f} -> {new_end:.1f}  "
          f"({clip['duration']:.1f}s raw)")

    name = f"short_{index:02d}"
    final = g_folder / f"{name}_final.mp4"
    if final.is_file():
        shutil.move(str(final), str(prev_final / final.name))
        print(f"   moved {final.name} -> _previous/{stamp}")
    for pattern in (f"{name}_captions*.json", f"{name}_captions*.mp3", f"{name}_bed.wav",
                    f"{name}_tight.ass", f"{name}_brand.ass"):
        for path in (stage / "_work").glob(pattern):
            shutil.move(str(path), str(prev_work / path.name))
        for path in (g_folder / "_work").glob(pattern) if (g_folder / "_work").is_dir() else []:
            shutil.move(str(path), str(prev_work / ("g_" + path.name)))

backup = moments_path.with_name(f"moments_{stamp}.bak.json")
shutil.copyfile(moments_path, backup)
moments_path.write_text(json.dumps(moments, ensure_ascii=False, indent=2), encoding="utf-8")
shutil.copyfile(moments_path, stage / "moments.json")
print(f"moments.json updated (previous copy: {backup.name})")

"""Transcribe a short range of a sermon's master WAV to find a sentence boundary.

Usage: py -3.11 probe_range.py <stage_folder> <start_s> <end_s> [model]
Prints the re-timed sentences so a clip end can be moved onto a real sentence close.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "grace_shorts"))
import grace_shorts as core  # noqa: E402
import transcribe as tr  # noqa: E402
from llm import Gemini  # noqa: E402

stage = Path(sys.argv[1])
start = float(sys.argv[2])
end = float(sys.argv[3])
model = sys.argv[4] if len(sys.argv) > 4 else "gemini-3.5-flash-lite"

core.load_env()
keys = core.gemini_key()
audio = stage / "_work" / "audio.wav"
cache = Path(__file__).with_name("probe_cache") / f"{stage.name[:11]}_{int(start)}_{int(end)}.json"
segments = tr.transcribe_clip(audio, start, end, Gemini(keys, model=model), cache_path=cache)
for s in segments:
    print(f"{s['start']:8.2f}-{s['end']:8.2f}  {s['text']}")

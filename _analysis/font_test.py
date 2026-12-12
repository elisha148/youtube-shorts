"""Render the same Telugu captions in several font/size/weight variants for comparison.

Writes _analysis/fonts/<variant>.png. Usage: py -3.11 font_test.py
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "grace_shorts"))
from captions import build_ass  # noqa: E402
from util import ffmpeg_path_arg  # noqa: E402

OUT = Path(__file__).with_name("fonts")
OUT.mkdir(exist_ok=True)

CARD_A = [{"start": 0.0, "end": 5.0,
           "text": "దీంట్లో తెలుసా? భరోసా, ధైర్యం, శ్రమలో, మరణములో, దుఃఖములో కూడా"}]
CARD_B = [{"start": 0.0, "end": 5.0,
           "text": "క్రీస్తు సృష్టించారు ప్రార్థన వ్రాయబడింది క్షమాపణ ప్రభువు"}]

# (label, font, size, bold, max_chars)
VARIANTS = [
    ("nirmala_62_bold", "Nirmala UI", 62, True, 26),
    ("skd_96_bold", "Sree Krushnadevaraya", 96, True, 26),
    ("skd_96_regular", "Sree Krushnadevaraya", 96, False, 26),
    ("skd_90_bold_w32", "Sree Krushnadevaraya", 90, True, 32),
]

import captions  # noqa: E402

for label, font, size, bold, max_chars in VARIANTS:
    original_wrap = captions._wrap
    captions._wrap = lambda text, max_chars=max_chars: original_wrap(text, max_chars)
    try:
        ass_a = build_ass(CARD_A, 0.0, 5.0, OUT / f"{label}_a.ass", font=font)
        ass_b = build_ass(CARD_B, 0.0, 5.0, OUT / f"{label}_b.ass", font=font,
                          top_offset_px=int(size * 3.4))
    finally:
        captions._wrap = original_wrap
    for p in (ass_a, ass_b):
        text = p.read_text(encoding="utf-8").replace("{\\fad(120,120)}", "")
        text = text.replace(f",{font},62,", f",{font},{size},")
        if not bold:
            text = text.replace(",-1,0,0,0,100,100,0,0,1,5,2,", ",0,0,0,0,100,100,0,0,1,5,2,")
        p.write_text(text, encoding="utf-8")
    png = OUT / f"{label}.png"
    fonts_dir = ffmpeg_path_arg("C:/Windows/Fonts")
    graph = (f"ass=filename='{ffmpeg_path_arg(ass_a)}':fontsdir='{fonts_dir}':shaping=complex,"
             f"ass=filename='{ffmpeg_path_arg(ass_b)}':fontsdir='{fonts_dir}':shaping=complex,"
             f"crop=1080:820:0:180,scale=720:-2")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
           "-f", "lavfi", "-i", "color=c=0x3a4048:s=1080x1920:d=1:r=1",
           "-vf", graph, "-frames:v", "1", "-update", "1", str(png)]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(f"{label:18} {'ok' if png.is_file() else 'FAILED ' + proc.stderr[-200:]}")

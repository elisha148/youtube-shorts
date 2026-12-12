"""Overlay caption variants on a real framed still so legibility is judged in context.

Each variant positions lines itself (one Dialogue per line with \\pos) so the inter-line
spacing can be set per font; libass otherwise spaces lines by the font's own tall
ascent+descent, which for Sree Krushnadevaraya leaves big gaps.
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "grace_shorts"))
import captions  # noqa: E402
from util import ffmpeg_path_arg  # noqa: E402

OUT = Path(__file__).with_name("fonts")
STILL = OUT / "frame_s04.png"
TEXT = sys.argv[1] if len(sys.argv) > 1 else \
    "దీంట్లో తెలుసా? భరోసా, ధైర్యం, శ్రమలో, మరణములో, దుఃఖములో కూడా"

# label, font, size, wrap chars, line spacing factor (x Fontsize)
VARIANTS = [
    ("ctx_skd_108_w30_s078", "Sree Krushnadevaraya", 108, 30, 0.78),
    ("ctx_skd_108_w30_s072", "Sree Krushnadevaraya", 108, 30, 0.72),
]


def ass_for(font, size, wrap, spacing, path):
    text = captions._highlight(captions._escape(TEXT))
    lines = captions._wrap(text, wrap).split("\\N")
    top = 250
    step = int(round(size * spacing))
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{font},{size},{captions.WHITE}&,{captions.GOLD}&,{captions.BLACK}&,&H64000000,-1,0,0,0,100,100,0,0,1,5,2,8,70,70,250,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = [f"Dialogue: 0,0:00:00.00,0:00:05.00,Cap,,0,0,0,,{{\\an8\\pos(540,{top + i * step})}}{line}"
              for i, line in enumerate(lines)]
    path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return path, len(lines), step


for label, font, size, wrap, spacing in VARIANTS:
    ass, n, step = ass_for(font, size, wrap, spacing, OUT / f"{label}.ass")
    png = OUT / f"{label}.png"
    graph = (f"ass=filename='{ffmpeg_path_arg(ass)}':fontsdir='{ffmpeg_path_arg('C:/Windows/Fonts')}'"
             f":shaping=complex,crop=1080:700:0:160,scale=720:-2")
    proc = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(STILL),
                           "-vf", graph, "-frames:v", "1", "-update", "1", str(png)],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(f"{label:24} lines={n} step={step}px  {'ok' if png.is_file() else proc.stderr[-200:]}")

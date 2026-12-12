"""Mock of a richer Short layout, for discussion only (not wired into the pipeline).

Shows: a designed gradient background instead of the blurred frame, a hook title in
the top band, the video in the middle, a scripture card in the lower band, and the
usual series label and church credit.
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "grace_shorts"))
from util import ffmpeg_path_arg  # noqa: E402

OUT = Path(__file__).with_name("mock")
OUT.mkdir(exist_ok=True)
SRC = Path(r"G:\sridhar-shorts\2zAvzE27_qE_sovereign_god_vinakamumdee\video.mp4")
WHEN = 4017.0
FONT = "Sree Krushnadevaraya"
FONTS = Path(__file__).resolve().parents[1] / "grace_shorts" / "fonts"

HOOK = "శ్రమలోనూ చిరునవ్వు చెరగకూడదు"
CAPTION = ["హృదయంలో ధైర్యం తగ్గుకుండా", "ఉండడానికి సీక్రెట్ చెప్తున్నాడు."]
VERSE_REF = "ద్వితీయోపదేశకాండము 32:39"
VERSE = ["గాయపరచువాడను, స్వస్థపరచువాడను;", "పుట్టించువాడను, మరణము నొందించువాడను"]

HEADER = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Hook,{FONT},132,&H0000D7FF&,&H00FFFFFF&,&H00000000&,&H64000000,-1,0,0,0,100,100,0,0,1,5,3,8,60,60,0,1
Style: Cap,{FONT},108,&H00FFFFFF&,&H0000D7FF&,&H00000000&,&H64000000,-1,0,0,0,100,100,0,0,1,5,2,8,70,70,0,1
Style: Ref,Nirmala UI,44,&H0000D7FF&,&H00FFFFFF&,&H00000000&,&H64000000,-1,0,0,0,100,100,0,0,1,3,1,8,60,60,0,1
Style: Verse,{FONT},92,&H00FFFFFF&,&H00FFFFFF&,&H00000000&,&H64000000,0,0,0,0,100,100,0,0,1,4,2,8,60,60,0,1
Style: Series,Nirmala UI,54,&H00FFFFFF&,&H00FFFFFF&,&H00000000&,&H64000000,-1,0,0,0,100,100,0,0,1,4,2,9,40,48,56,1
Style: Credit,Nirmala UI,42,&H00FFFFFF&,&H00FFFFFF&,&H00000000&,&H64000000,0,0,0,0,100,100,0,0,1,3,1,2,40,40,64,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def events(variant: str) -> str:
    lines = []
    t = "0:00:00.00,0:00:05.00"
    lines.append(f"Dialogue: 0,{t},Series,,0,0,0,,{{\\alpha&H20&}}Sovereign God")
    lines.append(f"Dialogue: 0,{t},Credit,,0,0,0,,{{\\alpha&H40&}}Vizag Bible Church")
    if variant == "hook":
        # First ~2 s of the Short: the pick's title as a big hook, captions start after.
        lines.append(f"Dialogue: 0,{t},Hook,,0,0,0,,{{\\an8\\pos(540,300)}}{HOOK}")
    else:
        for i, line in enumerate(CAPTION):
            lines.append(f"Dialogue: 0,{t},Cap,,0,0,0,,{{\\an8\\pos(540,{250 + i * 84})}}{line}")
    # Lower band: scripture card, shown while the verse is being quoted.
    lines.append(f"Dialogue: 0,{t},Ref,,0,0,0,,{{\\an8\\pos(540,1420)}}{VERSE_REF}")
    for i, line in enumerate(VERSE):
        lines.append(f"Dialogue: 0,{t},Verse,,0,0,0,,{{\\an8\\pos(540,{1490 + i * 76})}}{line}")
    return "\n".join(lines) + "\n"


for variant in ("hook", "caption"):
    ass = OUT / f"mock_{variant}.ass"
    ass.write_text(HEADER + events(variant), encoding="utf-8")
    png = OUT / f"mock_{variant}.png"
    # Background: dark navy gradient with a soft warm glow behind the video, plus a
    # thin gold rule above and below the video window.
    graph = (
        "[1:v]format=rgba[bg];"
        "[0:v]scale=1296:-2,crop=1080:729:108:0,unsharp=5:5:0.4[fg];"
        "[bg][fg]overlay=0:595[comp];"
        "[comp]drawbox=0:589:1080:4:0x00d7ff@0.55:t=fill,drawbox=0:1326:1080:4:0x00d7ff@0.55:t=fill,"
        # Verse card backing: translucent panel in the lower band.
        "drawbox=60:1390:960:290:0x000000@0.35:t=fill,"
        f"ass=filename='{ffmpeg_path_arg(ass)}':fontsdir='{ffmpeg_path_arg(FONTS)}':shaping=complex,"
        "scale=540:-2"
    )
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
           "-ss", f"{WHEN:.3f}", "-i", str(SRC),
           "-f", "lavfi", "-i",
           "gradients=s=1080x1920:c0=0x08131f:c1=0x16304f:c2=0x0b1b2b:x0=540:y0=0:x1=540:y1=1920:nb_colors=3:d=1:r=1,"
           "vignette=PI/4",
           "-filter_complex", graph, "-frames:v", "1", "-update", "1", str(png)]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(variant, "ok" if png.is_file() else proc.stderr[-400:])

"""Build ASS subtitle files for burned-in Telugu captions.

Caption cards are verbatim transcript sentences with the transcript's own timings; words
are never regrouped across sentence boundaries. A sentence too long for one card is
shown as consecutive cards that share its time span in proportion to their length, so
no word is dropped. Captions sit at the TOP of the frame by default: the blur layout
centres the video, so captions land in the blurred band above it and never cover the
preacher.

Fonts. The default is Sree Krushnadevaraya (OFL, shipped in ./fonts), chosen for its
clearer Telugu letterforms; Nirmala UI remains available. libass sizes a font so that
its OS/2 win ascent + descent equals the ASS Fontsize, and Sree Krushnadevaraya reserves
2.06 em for that against Nirmala UI's 1.33 em, so each font carries its own size, wrap
width and line spacing in FONT_PROFILES. Lines are positioned individually (one event
per line) because libass's own line spacing follows the same tall metric and would leave
large gaps. Spacing must stay 0: any letter spacing makes libass place glyphs
individually, which splits conjuncts and exposes the viramas - the same defect the
`subtitles` filter causes.
"""

import re
from pathlib import Path

PROJECT_FONTS = Path(__file__).with_name("fonts")

DEFAULT_FONT = "Sree Krushnadevaraya"
FALLBACK_FONT = "Nirmala UI"

# size: ASS Fontsize. wrap: soft-wrap budget in characters per line (Telugu glyphs are
# wide; Sree Krushnadevaraya is ~28% narrower than Nirmala UI at the same body height).
# spacing: distance between line tops as a fraction of Fontsize; measured so a line
# with deep below-base conjuncts (ప్రార్థన) clears a following line with tall marks (దీ).
FONT_PROFILES = {
    "Sree Krushnadevaraya": {"size": 108, "wrap": 30, "spacing": 0.78},
    "Nirmala UI": {"size": 62, "wrap": 26, "spacing": 1.0},
}
GENERIC_PROFILE = {"size": 62, "wrap": 26, "spacing": 1.0}
MAX_LINES = 3

# ASS colours are &HAABBGGRR.
WHITE = "&H00FFFFFF"
GOLD = "&H0000D7FF"
BLACK = "&H00000000"

# Highlight style picks out one keyword per card in gold. These are the kinds of words
# the picker tells us carry weight in a Telugu sermon; English words the preacher uses
# are also candidates since they are usually the emphasised term.
HIGHLIGHT_WORDS = {
    "దేవుడు", "దేవుని", "దేవునికి", "యేసు", "క్రీస్తు", "ప్రభువు", "ప్రభువా",
    "ప్రేమ", "కృప", "విశ్వాసం", "విశ్వాసము", "నిరీక్షణ", "రక్షణ", "పాపం", "పాపము",
    "సిలువ", "మరణం", "జీవం", "పరిశుద్ధాత్మ", "వాక్యం", "వాక్యము", "ప్రార్థన",
    "సంఘం", "సంఘము", "ఆశీర్వాదం", "నీతిమంతుడు", "మహిమ", "శ్రమ", "శ్రమలు",
}


def font_installed(font: str) -> bool:
    """True if Windows knows the family or ./fonts ships it (libass finds both)."""
    stem = font.replace(" ", "").lower()
    if PROJECT_FONTS.is_dir():
        for path in PROJECT_FONTS.glob("*.[to]tf"):
            if stem in path.stem.replace(" ", "").replace("-", "").lower():
                return True
    try:
        import winreg
    except ImportError:
        return False
    for root in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        try:
            key = winreg.OpenKey(root, r"Software\Microsoft\Windows NT\CurrentVersion\Fonts")
        except OSError:
            continue
        with key:
            index = 0
            while True:
                try:
                    name, _, _ = winreg.EnumValue(key, index)
                except OSError:
                    break
                index += 1
                if name.lower().startswith(font.lower()):
                    return True
    return False


def resolve_font(font: str | None) -> str:
    """The requested font if it can be rendered, else the Windows fallback (warned)."""
    wanted = font or DEFAULT_FONT
    if font_installed(wanted):
        return wanted
    print(f"      font '{wanted}' not found; captions fall back to {FALLBACK_FONT}")
    return FALLBACK_FONT


def profile_for(font: str) -> dict:
    return dict(FONT_PROFILES.get(font, GENERIC_PROFILE))


def _ass_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    h = int(seconds // 3600)
    m = int(seconds % 3600 // 60)
    s = seconds % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def _escape(text: str) -> str:
    return text.replace("\\", "").replace("{", "(").replace("}", ")").strip()


def _wrap_lines(text: str, max_chars: int) -> list[str]:
    """Soft-wrap plain text at word boundaries into lines of at most max_chars.

    Runs on text without markup, so a highlighted word's colour tags cannot inflate
    its measured length and force a spurious line break.
    """
    lines, current = [], ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if len(candidate) > max_chars and current:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def _wrap(text: str, max_chars: int = 26) -> str:
    """Kept for callers that want a single ASS string with hard breaks."""
    return "\\N".join(_wrap_lines(text, max_chars))


def _highlight_lines(lines: list[str]) -> list[str]:
    """Colour the first weighty word of the card gold, then back to white."""
    done = False
    out = []
    for line in lines:
        tokens = line.split()
        if not done:
            for index, token in enumerate(tokens):
                bare = re.sub(r"[^\w\u0c00-\u0c7f]", "", token)
                is_english = bare.isascii() and bare.isalpha() and len(bare) > 3
                if bare in HIGHLIGHT_WORDS or is_english:
                    tokens[index] = f"{{\\c{GOLD}&}}{token}{{\\c{WHITE}&}}"
                    done = True
                    break
        out.append(" ".join(tokens))
    return out


def _highlight(text: str) -> str:
    return _highlight_lines([text])[0]


def _cards(text: str, start: float, end: float, max_chars: int) -> list[tuple]:
    """Split one sentence into (start, end, lines) cards of at most MAX_LINES each.

    Time is shared in proportion to the characters shown, so a long sentence is read
    at an even pace instead of losing its tail.
    """
    lines = _wrap_lines(text, max_chars)
    if not lines:
        return []
    groups = [lines[i:i + MAX_LINES] for i in range(0, len(lines), MAX_LINES)]
    total = sum(len(" ".join(g)) for g in groups) or 1
    cards = []
    cursor = start
    for index, group in enumerate(groups):
        share = len(" ".join(group)) / total
        card_end = end if index == len(groups) - 1 else cursor + (end - start) * share
        cards.append((cursor, card_end, group))
        cursor = card_end
    return cards


def build_ass(
    segments: list,
    clip_start: float,
    clip_end: float,
    out_path: Path,
    style: str = "highlight",
    font: str = DEFAULT_FONT,
    position: str = "top",
    top_offset_px: int = 0,
    font_size: int = None,
) -> Path:
    """Write an ASS file for the sentences inside [clip_start, clip_end].

    Segment times are absolute sermon seconds; they are shifted so the card appears at
    the right moment of the cut Short. position="top" places the first line 250 px
    from the top (plus top_offset_px), which lands in the blurred band above the video.
    """
    font = resolve_font(font)
    profile = profile_for(font)
    size = int(font_size or profile["size"])
    step = int(round(size * profile["spacing"]))
    top_margin = 250 + max(0, int(top_offset_px))
    bottom_margin = 200

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{font},{size},{WHITE}&,{GOLD}&,{BLACK}&,&H64000000,-1,0,0,0,100,100,0,0,1,5,2,8,70,70,{top_margin},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    events = []
    for seg in segments:
        start = float(seg["start"])
        end = float(seg["end"])
        if end <= clip_start or start >= clip_end:
            continue
        local_start = max(0.0, start - clip_start)
        local_end = min(clip_end - clip_start, end - clip_start)
        if local_end - local_start < 0.15:
            continue
        text = _escape(str(seg.get("text") or ""))
        if not text:
            continue
        for card_start, card_end, lines in _cards(text, local_start, local_end, profile["wrap"]):
            if style == "highlight":
                lines = _highlight_lines(lines)
            count = len(lines)
            for index, line in enumerate(lines):
                if position == "top":
                    # \an8 anchors each line's top centre; MarginV is ignored with \pos.
                    tag = f"\\an8\\pos(540,{top_margin + index * step})"
                else:
                    y = 1920 - bottom_margin - (count - 1 - index) * step
                    tag = f"\\an2\\pos(540,{y})"
                events.append(
                    f"Dialogue: 0,{_ass_time(card_start)},{_ass_time(card_end)},Cap,,0,0,0,,"
                    f"{{{tag}\\fad(120,120)}}{line}"
                )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return out_path

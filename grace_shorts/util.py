"""Shared helpers: timestamps, subprocess wrappers, ffprobe, Telugu slugs."""

import json
import shutil
import subprocess
import sys


def require_tool(name: str) -> str:
    path = shutil.which(name)
    if not path:
        sys.exit(f"ERROR: '{name}' not found on PATH. Install it and retry.")
    return path


def fmt_ts(seconds: float) -> str:
    """Seconds -> HH:MM:SS (the format we hand to and expect back from the LLM)."""
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def parse_ts(value) -> float:
    """Parse HH:MM:SS / MM:SS / SS (or a raw number) into seconds."""
    if isinstance(value, (int, float)):
        return float(value)
    parts = str(value).strip().split(":")
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        raise ValueError(f"unparseable timestamp: {value!r}")
    total = 0.0
    for n in nums:
        total = total * 60 + n
    return total


def run(cmd: list, quiet: bool = True) -> subprocess.CompletedProcess:
    """Run a command, raising with captured stderr on failure."""
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE if quiet else None,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        tail = (proc.stderr or "").strip().splitlines()[-25:]
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd[:4])} ...\n" + "\n".join(tail)
        )
    return proc


def probe_video(path) -> dict:
    """Return {width, height, duration, fps} for a media file."""
    proc = run([
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,avg_frame_rate",
        "-show_entries", "format=duration",
        "-of", "json", str(path),
    ])
    data = json.loads(proc.stdout)
    stream = (data.get("streams") or [{}])[0]

    fps = 30.0
    rate = stream.get("avg_frame_rate") or "30/1"
    try:
        num, _, den = rate.partition("/")
        if den and float(den) != 0:
            fps = float(num) / float(den)
    except (ValueError, ZeroDivisionError):
        pass

    return {
        "width": int(stream.get("width") or 0),
        "height": int(stream.get("height") or 0),
        "duration": float(data.get("format", {}).get("duration") or 0.0),
        "fps": fps,
    }


def ffmpeg_path_arg(path) -> str:
    """Escape a Windows path for use *inside* an ffmpeg filtergraph value."""
    text = str(path).replace("\\", "/")
    # A drive-letter colon would otherwise be read as a filter option separator.
    return text.replace(":", r"\:")


# --- Telugu -> Latin, for folder names only -------------------------------------------
#
# Sermon titles on this channel are usually pure Telugu. Dropping non-ASCII characters
# leaves nothing, so every such folder would be named "<id>_sermon" and tell you nothing
# about the sermon. A rough transliteration is not linguistically precise, but it makes
# folder names readable and, more importantly, stable and distinct.

_TE_VOWELS = {
    "\u0c05": "a", "\u0c06": "aa", "\u0c07": "i", "\u0c08": "ii",
    "\u0c09": "u", "\u0c0a": "uu", "\u0c0b": "ru", "\u0c0c": "lu",
    "\u0c0e": "e", "\u0c0f": "ee", "\u0c10": "ai",
    "\u0c12": "o", "\u0c13": "oo", "\u0c14": "au",
}

_TE_CONSONANTS = {
    "\u0c15": "k", "\u0c16": "kh", "\u0c17": "g", "\u0c18": "gh", "\u0c19": "ng",
    "\u0c1a": "ch", "\u0c1b": "chh", "\u0c1c": "j", "\u0c1d": "jh", "\u0c1e": "ny",
    "\u0c1f": "t", "\u0c20": "th", "\u0c21": "d", "\u0c22": "dh", "\u0c23": "n",
    "\u0c24": "t", "\u0c25": "th", "\u0c26": "d", "\u0c27": "dh", "\u0c28": "n",
    "\u0c2a": "p", "\u0c2b": "ph", "\u0c2c": "b", "\u0c2d": "bh", "\u0c2e": "m",
    "\u0c2f": "y", "\u0c30": "r", "\u0c31": "r", "\u0c32": "l", "\u0c33": "l",
    "\u0c34": "lh", "\u0c35": "v", "\u0c36": "s", "\u0c37": "sh", "\u0c38": "s",
    "\u0c39": "h",
}

# Dependent vowel signs. These replace the consonant's inherent "a".
_TE_MATRAS = {
    "\u0c3e": "aa", "\u0c3f": "i", "\u0c40": "ii", "\u0c41": "u", "\u0c42": "uu",
    "\u0c43": "ru", "\u0c44": "ruu", "\u0c46": "e", "\u0c47": "ee", "\u0c48": "ai",
    "\u0c4a": "o", "\u0c4b": "oo", "\u0c4c": "au",
}

_TE_MARKS = {"\u0c01": "n", "\u0c02": "m", "\u0c03": "h"}
_TE_VIRAMA = "\u0c4d"


def translit_telugu(text: str) -> str:
    """Rough Telugu -> Latin so Telugu titles produce readable folder slugs.

    A consonant carries an inherent "a" unless a vowel sign or a virama follows it,
    which is what keeps conjuncts (ప్ర -> pra) from gaining a stray vowel.
    """
    out = []
    i = 0
    length = len(text)
    while i < length:
        ch = text[i]
        if ch in _TE_CONSONANTS:
            out.append(_TE_CONSONANTS[ch])
            nxt = text[i + 1] if i + 1 < length else ""
            if nxt == _TE_VIRAMA:
                i += 2          # dead consonant, the cluster continues
                continue
            if nxt in _TE_MATRAS:
                out.append(_TE_MATRAS[nxt])
                i += 2
                continue
            out.append("a")     # inherent vowel
            i += 1
            continue
        if ch in _TE_VOWELS:
            out.append(_TE_VOWELS[ch])
        elif ch in _TE_MARKS:
            out.append(_TE_MARKS[ch])
        elif "\u0c66" <= ch <= "\u0c6f":
            out.append(chr(ord("0") + ord(ch) - 0x0C66))
        elif ch in _TE_MATRAS or ch == _TE_VIRAMA:
            pass                # stray sign with no consonant to attach to
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def _truncate_words(slug: str, limit: int) -> str:
    """Cut to limit without leaving a half word, provided enough text survives."""
    if len(slug) <= limit:
        return slug
    cut = slug[:limit]
    if slug[limit] == "_":
        return cut
    if "_" in cut:
        head = cut.rsplit("_", 1)[0]
        if len(head) >= limit * 0.6:
            return head
    return cut


def slugify(text: str, limit: int = 50) -> str:
    """Folder-safe slug: transliterated, lowercase, underscore separated, whole words."""
    keep = []
    for ch in translit_telugu(text):
        if ch.isalnum() and ch.isascii():
            keep.append(ch.lower())
        elif ch in " -_":
            keep.append("_")
    slug = "".join(keep)
    while "__" in slug:
        slug = slug.replace("__", "_")
    slug = _truncate_words(slug.strip("_"), limit)
    return slug.strip("_") or "sermon"

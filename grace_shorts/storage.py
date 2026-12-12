"""Where every sermon lives: one self-contained folder per video.

Primary root is G:\\gck-videos-shorts. If that drive is missing or not writable, fall
back to a folder beside this package. Folder names are built here and only here; never
parse a folder name to recover a video id, because YouTube ids can contain underscores.
"""

import json
import os
import shutil
from pathlib import Path

PRIMARY = Path(r"G:\gck-videos-shorts")
FALLBACK = Path(__file__).resolve().parent / "gck-videos-shorts"
STAGING = Path(__file__).resolve().parent / "_staging"

VIDEO_NAME = "video.mp4"
VIDEO_MARKER = "video.json"
TRANSCRIPT_TXT = "transcript.txt"
TRANSCRIPT_JSON = "transcript.json"
BOOK_TXT = "transcript_book.txt"
MOMENTS_JSON = "moments.json"
DONE_MARKER = "done.json"
WORK_SUBDIR = "_work"

# How much of the title goes into the folder name.
SLUG_LIMIT = 40

# Folders the pipeline uses for its own bookkeeping, never a sermon.
RESERVED_NAMES = {"_cache", "_t", "_staging", WORK_SUBDIR}


def _writable(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".write-test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return True
    except Exception:
        return False


def resolve_root(explicit: str = None) -> Path:
    """Pick the storage root: explicit path, then G:, then the local fallback."""
    if explicit:
        root = Path(explicit)
        if _writable(root):
            return root
        print(f"  WARNING: {root} is not writable, falling back to {FALLBACK}")
        if _writable(FALLBACK):
            return FALLBACK
        raise RuntimeError(f"no writable storage: tried {root} and {FALLBACK}")

    if _writable(PRIMARY):
        return PRIMARY
    print(f"  WARNING: {PRIMARY} unavailable, using {FALLBACK}")
    if _writable(FALLBACK):
        return FALLBACK
    raise RuntimeError(f"no writable storage: tried {PRIMARY} and {FALLBACK}")


def resolve_staging(explicit: str = None) -> Path:
    """Local staging root used while a sermon is being built."""
    root = Path(explicit) if explicit else STAGING
    if _writable(root):
        return root
    raise RuntimeError(f"staging root is not writable: {root}")


# --- naming ---------------------------------------------------------------------------

def folder_name(video: dict) -> str:
    """The canonical folder name for a sermon: `<video-id>_<title-slug>`."""
    from util import slugify

    return f"{video['id']}_{slugify(video.get('title') or '', SLUG_LIMIT)}"


def write_marker(folder: Path, video: dict) -> Path:
    """Record identity and truthful source attribution for this self-contained folder."""
    fields = (
        "id", "title", "url", "duration", "channel", "channel_id", "channel_url",
        "uploader", "uploader_id", "uploader_url",
    )
    marker = {
        field: video.get(field)
        for field in fields
        if video.get(field) not in (None, "")
    }
    path = folder / VIDEO_MARKER
    path.write_text(json.dumps(marker, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def read_marker(folder: Path) -> dict:
    """The sermon a folder belongs to, from its own metadata. {} when unknown.

    `video.json` is written first, but older folders predate it, so fall back to the
    copies of the video dict that `moments.json` and `done.json` already carried.
    """
    for name in (VIDEO_MARKER, DONE_MARKER, MOMENTS_JSON):
        path = folder / name
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError, UnicodeDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        video = data.get("video") if isinstance(data.get("video"), dict) else data
        if isinstance(video, dict) and video.get("id"):
            return video
    return _marker_from_transcript(folder)


def _marker_from_transcript(folder: Path) -> dict:
    """Recover the sermon from the transcript header, for folders written before the
    marker existed. The header carries the title and the watch URL."""
    path = folder / TRANSCRIPT_TXT
    if not path.exists():
        return {}
    try:
        with path.open(encoding="utf-8", errors="replace") as handle:
            head = [next(handle, "").rstrip("\n") for _ in range(3)]
    except OSError:
        return {}

    title = ""
    url = ""
    for line in head:
        if line.startswith("TRANSCRIPT - "):
            title = line[len("TRANSCRIPT - "):].strip()
        elif "watch?v=" in line or "youtu.be/" in line:
            url = line.strip()
    if not url:
        return {}

    if "watch?v=" in url:
        video_id = url.split("watch?v=", 1)[1].split("&", 1)[0]
    else:
        video_id = url.rsplit("/", 1)[-1].split("?", 1)[0]
    if not video_id:
        return {}
    return {"id": video_id, "title": title, "url": url}


def sermon_folders(root: Path) -> list:
    """Every folder under root that is a sermon folder rather than bookkeeping."""
    if not root.is_dir():
        return []
    return sorted(
        (p for p in root.iterdir() if p.is_dir() and p.name not in RESERVED_NAMES),
        key=lambda p: p.name.lower(),
    )


def find_existing(root: Path, video_id: str) -> Path:
    """An existing folder for this video id, or None.

    Matched on the `video.json` marker first, then on the `<id>_` name prefix for
    folders written before the marker existed.
    """
    if not video_id or not root.is_dir():
        return None

    prefix_match = None
    for folder in sermon_folders(root):
        if read_marker(folder).get("id") == video_id:
            return folder
        if prefix_match is None and folder.name.startswith(f"{video_id}_"):
            prefix_match = folder
    return prefix_match


def video_dir(root: Path, video: dict) -> Path:
    """The one folder that holds everything for this sermon.

    Reuses the folder already on disk for this video id even if its name no longer
    matches the current title, so re-runs resume instead of starting over.
    """
    existing = find_existing(root, video.get("id"))
    if existing is not None:
        return existing
    return root / folder_name(video)


def work_dir(folder: Path) -> Path:
    return folder / WORK_SUBDIR


# --- staging -> primary ---------------------------------------------------------------

def publish(staging_dir: Path, final_dir: Path) -> int:
    """Move a finished staging folder into the primary root.

    Only the exact names present in staging are replaced. Anything already in the
    destination that staging does not produce is left untouched.
    """
    if os.path.normcase(os.path.abspath(staging_dir)) == os.path.normcase(
            os.path.abspath(final_dir)):
        return 0
    final_dir.mkdir(parents=True, exist_ok=True)
    moved = _merge_move(staging_dir, final_dir)
    _prune_empty(staging_dir)
    return moved


def _merge_move(src: Path, dst: Path) -> int:
    moved = 0
    for item in src.iterdir():
        target = dst / item.name
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            moved += _merge_move(item, target)
            continue
        if target.exists():
            target.unlink()
        shutil.move(str(item), str(target))
        moved += 1
    return moved


def _prune_empty(folder: Path):
    """Drop the now-empty staging skeleton. Never touches a folder with files left."""
    for child in sorted(folder.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        if child.is_dir():
            try:
                child.rmdir()
            except OSError:
                pass
    try:
        folder.rmdir()
    except OSError:
        pass

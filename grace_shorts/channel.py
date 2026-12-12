"""YouTube access: list the channel, probe one URL, download at publishable quality.

Source quality is a hard requirement. Without cookies YouTube serves only a 360p
progressive stream for this channel; the 720p stream 403s partway through every time.
The only working fix is cookies from a logged-in session (Firefox is readable by
yt-dlp; Chromium browsers fail with DPAPI errors). `download.json` records the best
height achieved and whether cookies were used, so a re-run does not re-attempt a
download YouTube already refused under identical conditions.
"""

import json
import shutil
import time
from pathlib import Path

import yt_dlp

CHANNEL_URL = "https://www.youtube.com/@gracechurchkukatpally"

# yt-dlp needs a JS runtime to solve YouTube's signature challenge. Node is preferred.
JS_RUNTIMES = {}
if shutil.which("node"):
    JS_RUNTIMES = {"node": {}}
elif shutil.which("deno"):
    JS_RUNTIMES = {"deno": {}}


class _Hush:
    """Swallow yt-dlp's chatter; we print our own progress."""

    def debug(self, msg):
        pass

    def info(self, msg):
        pass

    def warning(self, msg):
        pass

    def error(self, msg):
        pass


def list_sermons(limit: int = 30, min_minutes: float = 20.0) -> list:
    """Recent uploads long enough to be sermons, newest first."""
    opts = {
        "quiet": True, "no_warnings": True, "skip_download": True,
        "extract_flat": True, "playlistend": limit, "logger": _Hush(),
    }
    _apply_youtube_options(opts)
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(f"{CHANNEL_URL}/videos", download=False)
    out = []
    for entry in info.get("entries") or []:
        duration = float(entry.get("duration") or 0)
        if duration < min_minutes * 60:
            continue
        out.append({
            "id": entry.get("id"),
            "title": entry.get("title") or "",
            "url": f"https://www.youtube.com/watch?v={entry.get('id')}",
            "duration": duration,
            "channel": info.get("channel") or info.get("uploader") or "",
            "channel_id": info.get("channel_id") or "",
            "channel_url": info.get("channel_url") or CHANNEL_URL,
            "uploader": info.get("uploader") or "",
            "uploader_id": info.get("uploader_id") or "",
            "uploader_url": info.get("uploader_url") or CHANNEL_URL,
        })
    return out


def probe_url(url: str) -> dict:
    """Metadata for one video URL without downloading, including real attribution."""
    opts = {"quiet": True, "no_warnings": True, "skip_download": True, "logger": _Hush()}
    _apply_youtube_options(opts)
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)
    return {
        "id": info.get("id"),
        "title": info.get("title") or "",
        "url": info.get("webpage_url") or url,
        "duration": float(info.get("duration") or 0.0),
        "channel": info.get("channel") or "",
        "channel_id": info.get("channel_id") or "",
        "channel_url": info.get("channel_url") or "",
        "uploader": info.get("uploader") or "",
        "uploader_id": info.get("uploader_id") or "",
        "uploader_url": info.get("uploader_url") or "",
    }


def source_attribution(video: dict) -> tuple[str, str]:
    """Return truthful source channel name/URL for upload metadata."""
    name = str(video.get("channel") or video.get("uploader") or "").strip()
    url = str(video.get("channel_url") or video.get("uploader_url") or "").strip()
    return name or "Original YouTube Channel", url or str(video.get("url") or "").strip()


def is_grace_source(video: dict) -> bool:
    """Identify the configured Grace Church source without labeling other channels."""
    name, url = source_attribution(video)
    normalized = f"{name} {url}".casefold().replace(" ", "")
    return "gracechurchkukatpally" in normalized


# YouTube gates the good streams behind a signed-in session. Without cookies the only
# route that reliably completes is the android client's progressive 360p stream; the
# 720p and audio-only streams 403 partway through even with a PO token provider and
# the EJS challenge solver installed. Order these best-quality-first and fall back.
PLAYER_CLIENTS = ([], ["android_vr"], ["tv"], ["ios"], ["web_safari"], ["android"])
VIDEO_CLIENTS = ([], ["android_vr"])
AUDIO_CLIENTS = (["android"], ["android_vr"], [])

# Set by the CLI. Cookies are what unlock 720p, so they are worth wiring up.
COOKIE_OPTS = {}


def set_cookies(cookie_file: str = None, from_browser: str = None):
    """Point yt-dlp at a cookies.txt or a browser profile, unlocking better formats."""
    COOKIE_OPTS.clear()
    if cookie_file:
        COOKIE_OPTS["cookiefile"] = cookie_file
    if from_browser:
        COOKIE_OPTS["cookiesfrombrowser"] = (from_browser, None, None, None)


def _apply_youtube_options(opts: dict, clients=None):
    """Add the current YouTube challenge/cookie options to a yt-dlp call.

    yt-dlp's logged-in default (``tv_downgraded``) can return "The page needs to be
    reloaded". Upstream's workaround is to include the default and web-embedded clients
    explicitly. The EJS component solves the signature challenge; Node executes it.
    """
    if clients:
        opts["extractor_args"] = {"youtube": {"player_client": clients}}
    elif COOKIE_OPTS:
        opts["extractor_args"] = {
            "youtube": {"player_client": ["default", "web_embedded"]}
        }
    if JS_RUNTIMES:
        opts["js_runtimes"] = JS_RUNTIMES
        opts["remote_components"] = {"ejs:github"}
    opts.update(COOKIE_OPTS)


# This channel uploads 720p60, so 720 is the realistic ceiling. Reject the 360p
# combined stream some player clients hand back.
MIN_HEIGHT = 540

# Records the best height we managed for a folder, so a re-run does not burn bandwidth
# re-attempting a download that YouTube already refused under the same conditions.
ATTEMPT_FILE = "download.json"


class LowQuality(Exception):
    """Raised when the best obtainable video is below the required height."""

    def __init__(self, path, height, required):
        super().__init__(f"best available {height}p is below the required {required}p")
        self.path = path
        self.height = height
        self.required = required


# Every video lives in its own folder, and the source file is always called this, so
# the folder is self-contained and can be re-processed on its own.
VIDEO_STEM = "video"


def download(video: dict, dest_dir: Path, max_height: int = 1080,
             min_height: int = MIN_HEIGHT, allow_low: bool = False) -> Path:
    """Download one sermon as `video.mp4` inside dest_dir, retrying across clients.

    Raises LowQuality when the best obtainable stream is below min_height and
    allow_low is False, so soft shorts are never produced by accident.
    """
    from util import probe_video

    dest_dir.mkdir(parents=True, exist_ok=True)
    have_cookies = bool(COOKIE_OPTS)
    attempt_path = dest_dir / ATTEMPT_FILE
    previous = {}
    if attempt_path.exists():
        try:
            previous = json.loads(attempt_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            previous = {}

    existing = _finished_file(dest_dir, VIDEO_STEM)
    if existing and _has_audio(existing):
        height = probe_video(existing)["height"]
        if height >= min_height or allow_low:
            print(f"  cached video: {existing.name} ({height}p)")
            return existing
        # A previous run already got the best YouTube will give under these cookie
        # conditions; do not re-download only to be refused again.
        if previous.get("cookies") == have_cookies and previous.get("height") == height:
            raise LowQuality(existing, height, min_height)

    _clear(dest_dir, VIDEO_STEM)
    last_error = None
    best = None

    for clients in PLAYER_CLIENTS:
        label = "/".join(clients) if clients else "default"
        opts = {
            "outtmpl": str(dest_dir / f"{VIDEO_STEM}.%(ext)s"),
            "format": f"bestvideo[height<={max_height}][ext=mp4]+bestaudio[ext=m4a]"
                      f"/bestvideo[height<={max_height}]+bestaudio"
                      f"/best[height<={max_height}]/best",
            "format_sort": ["res:1080", "fps"],
            "merge_output_format": "mp4",
            "quiet": True, "no_warnings": True, "noprogress": True,
            "logger": _Hush(),
            "retries": 10, "fragment_retries": 10, "extractor_retries": 3,
            # Sequential fragments avoid WinError 32 rename races on Windows.
            "concurrent_fragment_downloads": 1,
        }
        _apply_youtube_options(opts, clients)

        try:
            print(f"  downloading via {label} client ...")
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([video["url"]])
        except Exception as exc:
            last_error = exc
            print(f"    failed: {str(exc).splitlines()[0][:90]}")
            _clear(dest_dir, VIDEO_STEM)
            continue

        got = _finished_file(dest_dir, VIDEO_STEM)
        if not got or not _has_audio(got):
            last_error = RuntimeError("download produced no playable file")
            _clear(dest_dir, VIDEO_STEM)
            continue

        height = probe_video(got)["height"]
        print(f"    got {height}p ({got.stat().st_size / (1024 * 1024):.0f} MB)")
        if height >= min_height:
            _record(attempt_path, height, have_cookies)
            return got
        # Keep the low-res copy as a fallback while better clients are tried.
        if best is None or height > best[1]:
            if best is not None:
                best[0].unlink(missing_ok=True)
            best = (_stash(got, dest_dir, VIDEO_STEM), height)
        else:
            got.unlink(missing_ok=True)

    if best is not None:
        path, height = best
        final = dest_dir / f"{VIDEO_STEM}{path.suffix}"
        path.replace(final)
        _record(attempt_path, height, have_cookies)
        if allow_low:
            print(f"  accepting {height}p source (--allow-low-quality)")
            return final
        raise LowQuality(final, height, min_height)

    raise RuntimeError(f"could not download {video['url']}: {last_error}")


def _record(path: Path, height: int, cookies: bool):
    path.write_text(json.dumps({"height": height, "cookies": cookies}), encoding="utf-8")


def _has_audio(path: Path) -> bool:
    from util import run

    proc = run([
        "ffprobe", "-v", "error", "-select_streams", "a",
        "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(path),
    ])
    return "audio" in (proc.stdout or "")


def _clear(dest_dir: Path, stem: str) -> bool:
    """Remove leftovers from a previous attempt. Never fatal.

    Fragmented DASH downloads spawn worker threads that can still hold a handle on a
    .part file just after a failure. Deleting it then raises WinError 32, which used to
    abort the whole download instead of simply retrying.
    """
    locked = False
    for path in sorted(dest_dir.glob(f"{stem}.*")):
        # video.json is the folder's identity marker, never a download leftover.
        if path.name == "video.json":
            continue
        if "keep" in path.name:
            continue
        for _ in range(3):
            try:
                path.unlink(missing_ok=True)
                break
            except PermissionError:
                time.sleep(1.5)
            except OSError:
                break
        else:
            locked = True
            print(f"    note: {path.name} is still locked, leaving it")
    return locked


def _stash(path: Path, dest_dir: Path, stem: str) -> Path:
    """Hold on to a low-res download as a fallback while we try other clients."""
    kept = dest_dir / f"{stem}.keep{path.suffix}"
    kept.unlink(missing_ok=True)
    path.replace(kept)
    return kept


def _finished_file(dest_dir: Path, stem: str):
    """The completed download, ignoring .part/.ytdl fragments and the json marker."""
    for ext in ("mp4", "mkv", "webm"):
        candidate = dest_dir / f"{stem}.{ext}"
        if candidate.is_file() and candidate.stat().st_size > 100_000:
            return candidate
    return None

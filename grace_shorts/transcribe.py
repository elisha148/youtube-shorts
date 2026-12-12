"""Telugu transcription with Gemini audio, in resumable 300-second chunks.

Whisper returns non-words for Telugu even at `medium` and runs ~10x slower than
realtime on CPU, so Gemini audio is used instead. Every chunk is cached separately so a
quota-interrupted run resumes where it stopped.
"""

import json
import math
import wave
from array import array
from pathlib import Path

from llm import parse_json_array
from util import fmt_ts, parse_ts, run

# Gemini compresses the timeline on long audio: with 10-minute chunks it routinely
# stopped emitting timestamps around 480s, leaving up to 169s of speech unaccounted
# for and pulling later text to earlier times. Measured on the worst region, 300s
# chunks closed the gap to ~1s. Do not raise this without re-measuring coverage.
CHUNK_SECONDS = 300

# Caption alignment uses much shorter, audio-anchored windows. Gemini occasionally
# compresses a 40-60 second timeline even when the words are correct; limiting each
# timing window to roughly 12 seconds bounds that drift, while choosing boundaries at
# low-energy audio points avoids cutting a spoken word.
CLIP_CHUNK_SECONDS = 12.0
CLIP_CAPTION_CACHE_VERSION = 2
CLIP_BOUNDARY_SEARCH_SECONDS = 1.75
CLIP_MIN_PART_SECONDS = 5.0

ASR_PROMPT = """Transcribe this Telugu Christian sermon audio.

Rules:
- Telugu speech in Telugu script. Keep English words the preacher uses in English.
- Break into short segments at natural sentence or clause boundaries.
- Every segment needs accurate start and end times in MM:SS, relative to the START of
  this audio clip.
- Transcribe only what is actually spoken. Never invent, translate or summarise.
- Skip music-only, silent, and congregation-singing stretches.

Return ONLY a JSON array:
[{"start":"MM:SS","end":"MM:SS","text":"..."}]"""


def extract_audio(video_path: Path, out_path: Path) -> Path:
    """16 kHz mono wav, the master copy we cut chunks from."""
    if out_path.exists() and out_path.stat().st_size > 100_000:
        print(f"  cached audio: {out_path.name}")
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(video_path),
        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        str(out_path),
    ])
    return out_path


def transcribe(
    audio_path: Path,
    cache_path: Path,
    gemini,
    total_duration: float,
    chunk_dir: Path = None,
) -> tuple:
    """Transcribe the whole sermon. Returns (segments, complete).

    Each chunk's result is cached on its own, so a run interrupted by quota limits
    resumes exactly where it stopped instead of starting over. `complete` is False
    when any chunk is still missing, which tells the caller not to cut shorts yet.
    """
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            cached = {}
        # Transcripts made with a different chunk length have different timing
        # accuracy, so they are not reused.
        if (cached.get("complete") and cached.get("segments")
                and cached.get("chunk_seconds") == CHUNK_SECONDS):
            print(f"  cached transcript: {len(cached['segments'])} segments")
            return cached["segments"], True

    chunk_dir = chunk_dir or cache_path.parent / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    chunks = max(1, math.ceil(total_duration / CHUNK_SECONDS))
    segments = []
    missing = 0

    for index in range(chunks):
        offset = index * CHUNK_SECONDS
        length = min(CHUNK_SECONDS, total_duration - offset)
        if length < 5:
            continue

        label = f"{fmt_ts(offset)}-{fmt_ts(offset + length)}"
        # Chunk length is part of the name so caches from a different length are
        # never mistaken for these.
        part_json = chunk_dir / f"c{CHUNK_SECONDS}_{index:03d}.json"

        if part_json.exists():
            try:
                done = json.loads(part_json.read_text(encoding="utf-8"))
                segments.extend(done)
                print(f"  chunk {index + 1}/{chunks} {label}: {len(done)} segments (cached)")
                continue
            except json.JSONDecodeError:
                part_json.unlink(missing_ok=True)

        chunk_mp3 = chunk_dir / f"c{CHUNK_SECONDS}_{index:03d}.mp3"
        if not chunk_mp3.exists() or chunk_mp3.stat().st_size < 10_000:
            run([
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-ss", f"{offset}", "-t", f"{length}", "-i", str(audio_path),
                "-ac", "1", "-ar", "16000", "-c:a", "libmp3lame", "-b:a", "48k",
                str(chunk_mp3),
            ])

        try:
            found = parse_json_array(gemini.generate_with_audio(ASR_PROMPT, chunk_mp3))
        except Exception as exc:
            print(f"  chunk {index + 1}/{chunks} {label}: FAILED ({str(exc)[:80]})")
            missing += 1
            continue

        kept = [s for s in (_normalise(i, offset, length) for i in found) if s]
        if not kept:
            print(f"  chunk {index + 1}/{chunks} {label}: no speech returned")
            missing += 1
            continue

        part_json.write_text(json.dumps(kept, ensure_ascii=False), encoding="utf-8")
        segments.extend(kept)
        print(f"  chunk {index + 1}/{chunks} {label}: {len(kept)} segments")

    segments.sort(key=lambda s: s["start"])
    segments = _dedupe(segments)
    complete = missing == 0 and bool(segments)

    if segments:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({
            "engine": gemini.model,
            "chunk_seconds": CHUNK_SECONDS,
            "complete": complete,
            "segments": segments,
        }, ensure_ascii=False), encoding="utf-8")

    if complete:
        print(f"  transcript complete: {len(segments)} segments")
    else:
        print(f"  transcript INCOMPLETE: {missing} chunk(s) missing - "
              f"re-run later to finish this sermon")
    return segments, complete


def _normalise(item, offset: float, length: float):
    """Validate one segment and shift it into absolute sermon time."""
    if not isinstance(item, dict):
        return None
    text = str(item.get("text") or "").strip()
    if not text:
        return None
    try:
        start = parse_ts(item.get("start"))
        end = parse_ts(item.get("end"))
    except (ValueError, TypeError):
        return None

    # Ignore times the model placed outside the clip it was given.
    if end <= start or start < -1 or start > length + 5:
        return None
    end = min(end, length)
    if end <= start:
        return None

    return {"start": round(offset + start, 2), "end": round(offset + end, 2), "text": text}


def _dedupe(segments: list) -> list:
    """Drop repeats where the model emitted the same line twice."""
    out = []
    for seg in segments:
        if out:
            prev = out[-1]
            if seg["text"] == prev["text"] and abs(seg["start"] - prev["start"]) < 2:
                continue
        out.append(seg)
    return out


def text_in_range(segments: list, start: float, end: float) -> str:
    parts = [s["text"] for s in segments if s["end"] > start and s["start"] < end]
    return " ".join(parts).strip()


def segments_in_range(segments: list, start: float, end: float) -> list:
    return [s for s in segments if s["end"] > start and s["start"] < end]


def _nominal_clip_ranges(start: float, end: float) -> list[tuple[float, float]]:
    """Split a clip into short equal windows when WAV energy cannot be inspected."""
    length = end - start
    parts = max(1, math.ceil(length / CLIP_CHUNK_SECONDS))
    return [
        (start + length * index / parts, start + length * (index + 1) / parts)
        for index in range(parts)
    ]


def _audio_anchored_clip_ranges(
    audio_path: Path,
    start: float,
    end: float,
) -> list[tuple[float, float]]:
    """Choose short transcription windows whose joins fall at quiet audio points.

    The master audio is 16-bit mono PCM. Each nominal join may move by less than two
    seconds to the quietest 80 ms frame, which normally places it in a pause rather
    than inside a Telugu word. The known window offsets then anchor Gemini's local
    timestamps to the actual clip timeline.
    """
    length = end - start
    parts = max(1, math.ceil(length / CLIP_CHUNK_SECONDS))
    if parts == 1:
        return [(start, end)]

    try:
        with wave.open(str(audio_path), "rb") as wav:
            rate = wav.getframerate()
            channels = wav.getnchannels()
            if wav.getsampwidth() != 2 or rate <= 0 or channels <= 0:
                return _nominal_clip_ranges(start, end)
            wav.setpos(max(0, min(wav.getnframes(), int(round(start * rate)))))
            raw = wav.readframes(max(0, int(round(length * rate))))
    except (OSError, EOFError, wave.Error):
        return _nominal_clip_ranges(start, end)

    samples = array("h")
    samples.frombytes(raw)
    if not samples:
        return _nominal_clip_ranges(start, end)

    frame_samples = max(1, int(rate * 0.08))

    def energy(position: float) -> float:
        first = max(0, int(position * rate) * channels)
        last = min(len(samples), first + frame_samples * channels)
        channel_values = samples[first:last:channels]
        if not channel_values:
            return float("inf")
        return sum(abs(value) for value in channel_values) / len(channel_values)

    boundaries = [0.0]
    for index in range(1, parts):
        target = length * index / parts
        remaining_parts = parts - index
        low = max(
            boundaries[-1] + CLIP_MIN_PART_SECONDS,
            target - CLIP_BOUNDARY_SEARCH_SECONDS,
        )
        high = min(
            length - remaining_parts * CLIP_MIN_PART_SECONDS,
            target + CLIP_BOUNDARY_SEARCH_SECONDS,
        )
        if high <= low:
            boundary = target
        else:
            steps = max(1, int((high - low) / 0.08))
            candidates = (low + (high - low) * step / steps for step in range(steps + 1))
            boundary = min(candidates, key=energy)
        boundaries.append(boundary)
    boundaries.append(length)

    return [
        (round(start + boundaries[index], 3), round(start + boundaries[index + 1], 3))
        for index in range(len(boundaries) - 1)
    ]


def _valid_caption_cache(payload, start: float, end: float):
    """Return cached v2 segments only for this exact clip and timing algorithm."""
    if not isinstance(payload, dict):
        return None
    if payload.get("version") != CLIP_CAPTION_CACHE_VERSION:
        return None
    try:
        if abs(float(payload["start"]) - start) > 0.01:
            return None
        if abs(float(payload["end"]) - end) > 0.01:
            return None
        if float(payload.get("chunk_seconds")) != CLIP_CHUNK_SECONDS:
            return None
    except (KeyError, TypeError, ValueError):
        return None

    segments = payload.get("segments")
    if not isinstance(segments, list) or not segments:
        return None
    try:
        valid = all(
            isinstance(item, dict)
            and start - 0.01 <= float(item["start"]) < float(item["end"]) <= end + 0.01
            and bool(str(item.get("text") or "").strip())
            for item in segments
        )
    except (KeyError, TypeError, ValueError):
        valid = False
    ranges = payload.get("ranges")
    if not isinstance(ranges, list) or not ranges:
        return None
    try:
        ranges_valid = (
            abs(float(ranges[0]["start"]) - start) <= 0.01
            and abs(float(ranges[-1]["end"]) - end) <= 0.01
            and all(
                abs(float(ranges[index]["end"]) - float(ranges[index + 1]["start"]))
                <= 0.01
                for index in range(len(ranges) - 1)
            )
            and all(
                any(
                    float(item["end"]) > float(part["start"])
                    and float(item["start"]) < float(part["end"])
                    for item in segments
                )
                for part in ranges
            )
        )
    except (KeyError, TypeError, ValueError):
        ranges_valid = False
    return segments if valid and ranges_valid else None


def _part_cache_matches(payload, part_start: float, part_end: float):
    if not isinstance(payload, dict):
        return None
    if payload.get("version") != CLIP_CAPTION_CACHE_VERSION:
        return None
    try:
        if abs(float(payload["start"]) - part_start) > 0.01:
            return None
        if abs(float(payload["end"]) - part_end) > 0.01:
            return None
    except (KeyError, TypeError, ValueError):
        return None
    segments = payload.get("segments")
    return segments if isinstance(segments, list) and segments else None


def transcribe_clip(
    audio_path: Path,
    start: float,
    end: float,
    gemini,
    cache_path: Path = None,
) -> list:
    """Transcribe a Short in short, audio-anchored windows for accurate captions.

    Gemini can return correct words while compressing a 40-60 second timestamp
    timeline. Every window here is about 12 seconds and begins at a measured location
    in the PCM audio, so compression cannot accumulate across the Short. Accepted
    windows are cached separately for quota-safe resume. Returned timestamps are in
    absolute sermon time.
    """
    if cache_path and cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            cached = None
        segments = _valid_caption_cache(cached, start, end)
        if segments:
            return segments
        print("      rebuilding clip captions with audio-anchored timing")

    length = end - start
    if length <= 0:
        return []

    ranges = _audio_anchored_clip_ranges(audio_path, start, end)
    base_dir = cache_path.parent if cache_path else audio_path.parent
    stem = cache_path.stem if cache_path else f"clip_{int(round(start * 100))}"
    base_dir.mkdir(parents=True, exist_ok=True)

    segments = []
    for index, (part_start, part_end) in enumerate(ranges, 1):
        part_length = part_end - part_start
        part_json = base_dir / f"{stem}_v{CLIP_CAPTION_CACHE_VERSION}_{index:02d}.json"
        part_mp3 = base_dir / f"{stem}_v{CLIP_CAPTION_CACHE_VERSION}_{index:02d}.mp3"

        part_segments = None
        if part_json.exists():
            try:
                payload = json.loads(part_json.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                payload = None
            part_segments = _part_cache_matches(payload, part_start, part_end)

        if part_segments is None:
            run([
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-ss", f"{part_start:.3f}", "-t", f"{part_length:.3f}",
                "-i", str(audio_path),
                "-ac", "1", "-ar", "16000", "-c:a", "libmp3lame", "-b:a", "48k",
                str(part_mp3),
            ])
            try:
                found = parse_json_array(gemini.generate_with_audio(ASR_PROMPT, part_mp3))
            except Exception as exc:
                print(
                    f"      caption window {index}/{len(ranges)} failed "
                    f"({str(exc)[:70]})"
                )
                return []

            part_segments = []
            for item in found:
                seg = _normalise(item, part_start, part_length)
                if seg:
                    part_segments.append(seg)
            part_segments.sort(key=lambda item: item["start"])
            part_segments = _dedupe(part_segments)
            if not part_segments:
                print(
                    f"      caption window {index}/{len(ranges)} returned no "
                    "usable speech; alignment is incomplete"
                )
                return []
            part_json.write_text(json.dumps({
                "version": CLIP_CAPTION_CACHE_VERSION,
                "start": part_start,
                "end": part_end,
                "segments": part_segments,
            }, ensure_ascii=False, indent=2), encoding="utf-8")

        segments.extend(part_segments)
        print(
            f"      caption window {index}/{len(ranges)} "
            f"{part_start - start:.1f}-{part_end - start:.1f}s: "
            f"{len(part_segments)} sentence(s)"
        )

    segments.sort(key=lambda item: item["start"])
    segments = _dedupe(segments)
    if segments and cache_path:
        cache_path.write_text(json.dumps({
            "version": CLIP_CAPTION_CACHE_VERSION,
            "start": start,
            "end": end,
            "chunk_seconds": CLIP_CHUNK_SECONDS,
            "ranges": [{"start": a, "end": b} for a, b in ranges],
            "segments": segments,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    return segments

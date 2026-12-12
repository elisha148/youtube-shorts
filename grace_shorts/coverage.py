"""Check that a transcript actually covers its audio, and repair it where it does not.

`complete: true` in transcript.json only means every 300-second request came back with
something. It does not mean the replies covered their whole window. Gemini regularly
compresses a chunk's timeline, emitting the first couple of minutes and silently dropping
the rest, which leaves stretches of the sermon missing while the file still claims to be
complete. Every sermon checked so far was missing 7-30% of its speech this way.

This measures every unexplained stretch against the audio, so silence and singing are not
confused with lost speech, and optionally re-reads the ones holding speech in short
audio-anchored windows. Each window is cached, so a run stopped by a quota limit resumes
where it left off. Recovered text is only inserted into stretches the transcript left
empty, and the original files are backed up before anything is replaced.
"""

import argparse
import array
import json
import math
import shutil
import sys
import wave
from datetime import datetime
from pathlib import Path

import storage
import transcribe as tr
from llm import Gemini
from util import fmt_ts

# Below this a hole is ordinary breathing room between sentences.
MIN_GAP = 30.0
# Share of a gap that must be above the speech threshold before it counts as lost speech.
SPEECH_SHARE = 0.30
# Level below the stretch's own speech level that counts as a pause.
DROP_DB = 14.0


def load_segments(folder: Path) -> tuple:
    path = folder / storage.TRANSCRIPT_JSON
    data = json.loads(path.read_text(encoding="utf-8"))
    return data, data.get("segments") or []


def find_holes(segments: list, duration: float, minimum: float) -> list:
    """Stretches of the recording with no transcript, including a missing tail."""
    holes = []
    previous = 0.0
    for segment in segments:
        start = float(segment["start"])
        if start - previous >= minimum:
            holes.append((round(previous, 2), round(start, 2)))
        previous = max(previous, float(segment["end"]))
    if duration - previous >= minimum:
        holes.append((round(previous, 2), round(duration, 2)))
    return holes


def _envelope(audio: Path, start: float, end: float) -> list:
    with wave.open(str(audio), "rb") as handle:
        rate = handle.getframerate()
        if handle.getsampwidth() != 2 or handle.getnchannels() != 1:
            raise RuntimeError("master audio must be 16-bit mono PCM")
        handle.setpos(max(0, min(handle.getnframes(), int(round(start * rate)))))
        raw = handle.readframes(max(0, int(round((end - start) * rate))))
    samples = array.array("h")
    samples.frombytes(raw)
    step = max(1, int(rate * 0.05))
    levels = []
    for index in range(0, max(0, len(samples) - step + 1), step):
        window = samples[index:index + step]
        mean_square = sum(value * value for value in window) / len(window)
        rms = math.sqrt(mean_square)
        levels.append(20 * math.log10(rms / 32768.0) if rms > 0 else -120.0)
    return levels


def speech_share(audio: Path, start: float, end: float) -> float:
    """How much of a stretch is above its own speech threshold."""
    levels = _envelope(audio, start, end)
    if not levels:
        return 0.0
    ordered = sorted(levels)
    speech = ordered[int(len(ordered) * 0.75)]
    threshold = speech - DROP_DB
    return sum(1 for level in levels if level >= threshold) / len(levels)


def report(folder: Path, duration: float, minimum: float) -> list:
    data, segments = load_segments(folder)
    audio = storage.work_dir(folder) / "audio.wav"
    holes = find_holes(segments, duration, minimum)

    print(f"{len(segments)} segments, claims complete={data.get('complete')}, "
          f"engine {data.get('engine')}")
    print(f"audio {fmt_ts(duration)}, transcript ends {fmt_ts(float(segments[-1]['end']))}")
    if not holes:
        print(f"\nno unexplained stretch of {minimum:.0f}s or more")
        return []

    total = sum(b - a for a, b in holes)
    print(f"\n{len(holes)} unexplained stretch(es), {total:.0f}s total "
          f"({total / duration * 100:.1f}% of the recording)\n")
    speaking = []
    for start, end in holes:
        share = speech_share(audio, start, end)
        verdict = "SPEECH LOST" if share >= SPEECH_SHARE else "silence/music"
        if share >= SPEECH_SHARE:
            speaking.append((start, end))
        print(f"  {fmt_ts(start)}-{fmt_ts(end)} {end - start:7.1f}s  "
              f"active {share * 100:5.1f}%  {verdict}")
    lost = sum(b - a for a, b in speaking)
    print(f"\n{lost:.0f}s of speech to recover across {len(speaking)} stretch(es)")
    return speaking


def recover(folder: Path, duration: float, holes: list, model: str, pad: float) -> int:
    import grace_shorts as core

    core.load_env()
    audio = storage.work_dir(folder) / "audio.wav"
    recovery = storage.work_dir(folder) / "recovery"
    recovery.mkdir(parents=True, exist_ok=True)
    asr = Gemini(core.gemini_key(), model=model)

    found = []
    for start, end in holes:
        a = max(0.0, start - pad)
        b = min(duration, end + pad)
        name = f"gap_{int(round(a))}_{int(round(b))}"
        print(f"\n  {fmt_ts(a)}-{fmt_ts(b)}")
        segments = tr.transcribe_clip(audio, a, b, asr, cache_path=recovery / f"{name}.json")
        if not segments:
            print("    incomplete, cached windows kept; re-run to finish")
            continue
        found.extend(item for item in segments if start - pad <= item["start"] <= end + pad)
        print(f"    {len(segments)} sentence(s)")

    if not found:
        print("\nnothing recovered")
        return 0

    data, segments = load_segments(folder)
    merged = tr._dedupe(sorted(segments + found, key=lambda item: item["start"]))
    data["segments"] = merged

    candidate = recovery / "candidate_transcript.json"
    candidate.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    video = json.loads((folder / storage.VIDEO_MARKER).read_text(encoding="utf-8"))
    candidate_txt = candidate.with_name("candidate_transcript.txt")
    core.write_transcript(merged, video, {"duration": duration}, candidate_txt)

    backup = recovery / "backups" / datetime.now().strftime("%Y%m%d_%H%M%S")
    backup.mkdir(parents=True, exist_ok=True)
    for name in (storage.TRANSCRIPT_JSON, storage.TRANSCRIPT_TXT):
        if (folder / name).is_file():
            shutil.copy2(folder / name, backup / name)
    shutil.copyfile(candidate, folder / storage.TRANSCRIPT_JSON)
    shutil.copyfile(candidate_txt, folder / storage.TRANSCRIPT_TXT)

    print(f"\nadded {len(found)} segment(s): {len(segments)} -> {len(merged)}")
    print(f"originals backed up to {backup}")
    return len(found)


def main():
    parser = argparse.ArgumentParser(
        description="Verify and repair transcript coverage against the audio.")
    parser.add_argument("--folder", required=True)
    parser.add_argument("--duration", type=float, required=True,
                        help="authoritative audio duration in seconds")
    parser.add_argument("--min-gap", type=float, default=MIN_GAP)
    parser.add_argument("--recover", action="store_true",
                        help="re-read stretches holding speech and merge them in")
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--pad", type=float, default=1.0,
                        help="seconds of overlap either side of a stretch")
    args = parser.parse_args()

    folder = Path(args.folder)
    if not folder.is_dir():
        sys.exit(f"ERROR: not a folder: {folder}")

    holes = report(folder, args.duration, args.min_gap)
    if args.recover and holes:
        recover(folder, args.duration, holes, args.model, args.pad)
        print("\nre-checking coverage\n")
        report(folder, args.duration, args.min_gap)


if __name__ == "__main__":
    main()

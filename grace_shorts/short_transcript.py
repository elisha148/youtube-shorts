"""Transcribe a finished Short from its own audio.

A tightened Short has had pauses cut out, so the sermon transcript's timings no longer
line up with it. This reads the rendered file itself, in short audio-anchored windows,
and writes a transcript next to it. Windows are cached, so a run stopped by a quota limit
resumes where it left off instead of starting over.
"""

import argparse
import sys
from pathlib import Path

import grace_shorts as core
import storage
from llm import Gemini
from transcribe import transcribe_clip
from util import fmt_ts, probe_video, run


def extract_audio(video: Path, out_path: Path) -> Path:
    """16 kHz mono PCM, which is what the window boundary search needs."""
    if out_path.exists() and out_path.stat().st_size > 100_000:
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(video), "-vn", "-ac", "1", "-ar", "16000",
        "-c:a", "pcm_s16le", str(out_path),
    ])
    return out_path


def write_transcript(segments: list, video: Path, duration: float, out_path: Path):
    lines = [
        f"TRANSCRIPT - {video.name}",
        f"Duration : {duration:.2f}s",
        f"Segments : {len(segments)}",
        "Source   : transcribed from this Short's own audio, so the times below are",
        "           positions inside the Short, not inside the full sermon.",
        "=" * 70,
        "",
        "TIMESTAMPED",
        "-" * 70,
    ]
    lines += [f"[{fmt_ts(s['start'])} - {fmt_ts(s['end'])}] {s['text']}" for s in segments]
    lines += ["", "=" * 70, "CONTINUOUS TEXT", "-" * 70, "",
              " ".join(s["text"] for s in segments), ""]
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def main():
    p = argparse.ArgumentParser(description="Transcribe one finished Short.")
    p.add_argument("--video", required=True, help="path to the rendered Short")
    p.add_argument("--out", default=None, help="transcript path (default alongside it)")
    p.add_argument("--model", default=None)
    args = p.parse_args()

    video = Path(args.video)
    if not video.is_file():
        sys.exit(f"ERROR: not a file: {video}")

    core.load_env()
    info = probe_video(video)
    duration = float(info["duration"])

    work = storage.work_dir(video.parent)
    audio = extract_audio(video, work / f"{video.stem}_speech.wav")

    print(f"Transcribing {video.name} ({duration:.2f}s)")
    segments = transcribe_clip(
        audio, 0.0, duration, Gemini(core.gemini_key(), model=args.model),
        cache_path=work / f"{video.stem}_transcript.json",
    )
    if not segments:
        sys.exit("Transcription incomplete; cached windows were kept. Re-run to finish.")

    out_path = Path(args.out) if args.out else video.with_name(f"{video.stem}_transcript.txt")
    write_transcript(segments, video, duration, out_path)
    print(f"{len(segments)} segments -> {out_path}")


if __name__ == "__main__":
    main()

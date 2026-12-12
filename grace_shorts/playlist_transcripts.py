"""Transcripts for every video in a YouTube playlist, one sermon after another.

    py -3.11 playlist_transcripts.py "<playlist url>" [--out-dir DIR] [--only 1,5,9]

Each video goes through `sermon_run.py --transcript-only`, so it lands in its own
folder (transcript.txt / transcript.json) under the storage root. Re-running is safe:
finished sermons are skipped and partial ones resume from their chunk caches. A video
that hits the Gemini quota is reported and the run moves on to the next one.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import storage
import transcript_docx

HERE = Path(__file__).parent
QUOTA_EXIT = 75  # keep in step with sermon_run.QUOTA_EXIT


def playlist_entries(url: str):
    out = subprocess.run([sys.executable, "-m", "yt_dlp", "--flat-playlist", "-J", url],
                         capture_output=True, text=True, encoding="utf-8", check=True).stdout
    return [(e["id"], e["title"]) for e in json.loads(out)["entries"]]


def read_transcript(root: Path, vid: str, tries: int = 4):
    """Text of this video's transcript.txt, or None. Retries G: drive I/O errors
    (WinError 1117), which come and go, instead of letting one crash the whole run."""
    for attempt in range(tries):
        try:
            for d in sorted(root.glob(f"{vid}_*")):
                f = d / storage.TRANSCRIPT_TXT
                if f.is_file():
                    return f.read_text(encoding="utf-8")
            return None
        except OSError:
            time.sleep(3 * (attempt + 1))
    return None


def collect(entries, root: Path, dest: Path) -> int:
    """Copy every finished transcript into one folder, plus one combined file.

    The per-video folders stay untouched; this only adds copies. Files are named by
    playlist position, because the title's "Part N" is not unique or contiguous.
    """
    dest.mkdir(parents=True, exist_ok=True)
    word_dir = dest / "word"
    word_dir.mkdir(exist_ok=True)
    combined, docx_items, have, missing = [], [], 0, []
    for pos, (vid, title) in enumerate(entries, 1):
        text = read_transcript(root, vid)
        if text is None:
            missing.append((pos, vid))
            continue
        (dest / f"{pos:02d}_{vid}.txt").write_text(text, encoding="utf-8")
        title_line = " ".join(title.split())
        url = f"https://www.youtube.com/watch?v={vid}"
        transcript_docx.write_single(word_dir / f"{pos:02d}_{vid}.docx",
                                     f"#{pos:02d}  {title_line}", url, text)
        docx_items.append((f"#{pos:02d}  {title_line}", url, text))
        combined.append(f"{'=' * 80}\n#{pos:02d}  {title_line}\nhttps://www.youtube.com/watch?v={vid}\n"
                        f"{'=' * 80}\n\n{text.strip()}\n")
        have += 1
    transcript_docx.write_combined(dest / "ALL_TRANSCRIPTS.docx", docx_items)
    (dest / "ALL_TRANSCRIPTS.txt").write_text("\n\n".join(combined), encoding="utf-8")
    (dest / "MISSING.txt").write_text(
        "\n".join(f"{p:02d} {v}" for p, v in missing) or "none", encoding="utf-8")
    print(f"collected {have}/{len(entries)} into {dest}; missing: {missing}", flush=True)
    return have


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("url")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--only", default=None, help="comma-separated playlist positions (1-based)")
    p.add_argument("--collect-dir", default=r"G:\roma-patrika-transcripts",
                   help="one folder that receives a copy of every transcript")
    p.add_argument("--collect-only", action="store_true", help="just gather what exists")
    args = p.parse_args()

    entries = playlist_entries(args.url)
    wanted = {int(x) for x in args.only.split(",")} if args.only else None
    root = storage.resolve_root(args.out_dir)
    if args.collect_only:
        collect(entries, root, Path(args.collect_dir))
        return 0
    log = HERE / f"playlist_transcripts_{time.strftime('%Y%m%d_%H%M%S')}.log"
    print(f"{len(entries)} videos; root {root}; log {log}", flush=True)

    failed = []
    for pos, (vid, title) in enumerate(entries, 1):
        if wanted and pos not in wanted:
            continue
        # Finished = transcript.txt plus either our marker or the older pipeline's
        # done.json (written only after a complete, gap-checked run).
        done = [d for d in root.glob(f"{vid}_*") if (d / storage.TRANSCRIPT_TXT).is_file()
                and ((d / ".transcript_complete").is_file() or (d / storage.DONE_MARKER).is_file())]
        if done:
            print(f"[{pos}/{len(entries)}] skip (done) {vid}", flush=True)
            continue
        print(f"[{pos}/{len(entries)}] {vid}  {title[:60]!r}", flush=True)
        cmd = [sys.executable, str(HERE / "sermon_run.py"),
               f"https://www.youtube.com/watch?v={vid}", "--transcript-only"]
        if args.out_dir:
            cmd += ["--out-dir", args.out_dir]
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(f"\n===== {pos} {vid} {title}\n")
            fh.flush()
            # A crash with no quota exit code is usually the flaky G: drive; the work is
            # cached, so a retry resumes rather than starts over.
            for attempt in range(3):
                rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
                if rc in (0, QUOTA_EXIT):
                    break
                fh.write(f"\n--- exit {rc}, retry {attempt + 1}/3 in 30s ---\n")
                fh.flush()
                time.sleep(30)
        if rc == 0:
            for d in root.glob(f"{vid}_*"):
                (d / ".transcript_complete").write_text("ok", encoding="utf-8")
        else:
            failed.append((pos, vid))
        print(f"    -> {'ok' if rc == 0 else f'exit {rc} (see log)'}", flush=True)
        if rc == QUOTA_EXIT:
            print("Gemini quota is used up on every key and model. Stopping; progress is "
                  "cached. Re-run the same command after the daily reset (midnight Pacific).",
                  flush=True)
            break

    collect(entries, root, Path(args.collect_dir))
    print(f"finished; {len(failed)} not complete: {failed}", flush=True)
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())

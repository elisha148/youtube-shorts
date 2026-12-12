"""Turn Grace Church Telugu sermons into YouTube Shorts.

Batch:  python grace_shorts.py --latest 10 --count 5 --picker bedrock
Single: python grace_shorts.py --url <youtube-url> --count 4

Re-running is always safe: finished sermons skip, partial transcripts resume.
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import channel
import naming
import storage
import transcribe as tr
from captions import DEFAULT_FONT, build_ass
from llm import BEDROCK_MODEL, GEMINI_MODEL, Bedrock, Gemini, gemini_api_keys
from moments import MomentFinder, normalise_engagement_question
from render import render_short
from util import fmt_ts, probe_video, require_tool

ROOT = Path(__file__).resolve().parent


def load_env():
    """Read .env into the environment without clobbering real env vars."""
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def gemini_key(cli_key: str = None) -> list[str]:
    """Resolve one explicit key or all configured independent-project keys."""
    keys = gemini_api_keys(cli_key)
    if keys:
        return keys
    sys.exit(
        "ERROR: no Gemini API key. It transcribes the Telugu audio, so it is required.\n"
        "  For multiple projects, put GEMINI_API_KEYS=key1,key2,key3 in .env\n"
        "  Or use the legacy GEMINI_API_KEY=your-key setting.\n"
        f"  Configuration file: {ROOT / '.env'}\n"
        "  Get keys at https://aistudio.google.com/apikey"
    )


def build_picker(name: str, key, model: str = None):
    if name == "bedrock":
        return Bedrock(model=model)
    return Gemini(key, model=model or GEMINI_MODEL)


def parse_args():
    p = argparse.ArgumentParser(
        description="Turn Grace Church Telugu sermons into YouTube Shorts.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--url", help="process one specific video instead of the channel feed")
    p.add_argument("--latest", type=int, default=1, help="how many recent sermons (default 1)")
    p.add_argument("--all", action="store_true",
                   help="process every sermon on the channel, skipping ones already done")
    p.add_argument("--count", type=int, default=4, help="shorts per sermon (default 4)")
    p.add_argument("--list", action="store_true", help="list recent sermons and exit")
    p.add_argument("--out-dir", default=None,
                   help=f"storage root, one folder per video (default {storage.PRIMARY}, "
                        f"falling back to {storage.FALLBACK} if that drive is unavailable)")
    p.add_argument("--stage", action="store_true",
                   help="build each sermon in a local staging folder and move it to the "
                        "storage root when it finishes")
    p.add_argument("--stage-dir", default=None,
                   help=f"staging root for --stage (default {storage.STAGING})")
    p.add_argument("--check-names", action="store_true",
                   help="report the folder naming under the storage root and exit")
    p.add_argument("--fix-names", action="store_true",
                   help="rename folders whose name drifted from the current title, "
                        "then exit. Renames only, never deletes")
    p.add_argument("--redo", action="store_true",
                   help="re-process sermons that are already finished in the output folder")
    p.add_argument("--render-existing", action="store_true",
                   help="keep the existing moments.json picks and regenerate only their "
                        "captions, video cuts, and metadata; requires --url")
    p.add_argument("--analyze-only", action="store_true",
                   help="transcribe and pick moments, skip rendering")
    p.add_argument("--picker", default="gemini", choices=["gemini", "bedrock"],
                   help="which model chooses the moments. gemini is free, bedrock uses "
                        "Claude and costs a few cents per sermon (default gemini)")
    p.add_argument("--asr-model", default=GEMINI_MODEL,
                   help=f"Gemini model used for transcription (default {GEMINI_MODEL})")
    p.add_argument("--picker-model", default=None,
                   help=f"override picker model (bedrock default {BEDROCK_MODEL})")
    p.add_argument("--layout", default="blur", choices=["blur", "crop"],
                   help="blur = whole frame on a blurred backdrop (sharper on low-res "
                        "sources, default); crop = zoom into 9:16")
    p.add_argument("--focus", type=float, default=0.5,
                   help="horizontal framing, 0=left 0.5=middle 1=right (default 0.5)")
    p.add_argument("--zoom", type=float, default=1.0,
                   help="foreground zoom for blur layout, 1.0-1.5 (default 1.0)")
    p.add_argument("--captions", default="highlight",
                   choices=["highlight", "plain", "none"],
                   help="burned Telugu captions style (default highlight)")
    p.add_argument("--caption-pos", default="top", choices=["top", "bottom"],
                   help="where captions sit on the frame (default top)")
    p.add_argument("--caption-top-offset", type=int, default=0,
                   help="move top captions down by this many output pixels (default 0)")
    p.add_argument("--font", default=None, help="caption font family (default Sree Krushnadevaraya)")
    p.add_argument("--min-minutes", type=float, default=20.0,
                   help="ignore channel videos shorter than this (default 20)")
    p.add_argument("--min-height", type=int, default=540,
                   help="required source video height; skip the sermon if YouTube will "
                        "not serve it (default 540, needs cookies for 720p)")
    p.add_argument("--allow-low-quality", action="store_true",
                   help="render even when only a 360p source is available")
    p.add_argument("--crf", type=int, default=19, help="x264 quality, lower is better")
    p.add_argument("--api-key", help="one explicit Gemini key; otherwise uses "
                   "GEMINI_API_KEYS or GEMINI_API_KEY from .env")
    p.add_argument("--cookies", help="path to cookies.txt; unlocks 720p downloads")
    p.add_argument("--cookies-from-browser",
                   help="read YouTube cookies from a browser profile, e.g. firefox")
    args = p.parse_args()
    if args.render_existing and not args.url:
        p.error("--render-existing requires --url so the existing video folder is unambiguous")
    if args.render_existing and args.analyze_only:
        p.error("--render-existing cannot be combined with --analyze-only")
    return args


def resolve_videos(args) -> list:
    if args.url:
        return [channel.probe_url(args.url)]
    limit = 200 if args.all else 30
    sermons = channel.list_sermons(limit=limit, min_minutes=args.min_minutes)
    if not sermons:
        sys.exit("No sermons found on the channel matching the duration filter.")
    if args.all:
        return sermons
    return sermons[: max(1, args.latest)]


def already_done(video: dict, out_root: Path, want: int) -> bool:
    """A sermon counts as finished when its marker matches the requested count."""
    marker = storage.video_dir(out_root, video) / storage.DONE_MARKER
    if not marker.exists():
        return False
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    rendered = data.get("rendered", 0)
    return rendered >= min(want, data.get("picked", rendered))


def write_transcript(segments: list, video: dict, info: dict, path: Path):
    """The whole sermon transcript in one readable file, timestamps then plain text."""
    header = [
        f"TRANSCRIPT - {video['title']}",
        f"{video['url']}",
        f"Duration : {info['duration'] / 60:.1f} min",
        f"Segments : {len(segments)}",
        "=" * 70,
        "",
        "TIMESTAMPED",
        "-" * 70,
    ]
    timed = [f"[{fmt_ts(s['start'])} - {fmt_ts(s['end'])}] {s['text']}" for s in segments]
    plain = [
        "",
        "=" * 70,
        "CONTINUOUS TEXT",
        "-" * 70,
        "",
        " ".join(s["text"] for s in segments),
    ]
    path.write_text("\n".join(header + timed + plain), encoding="utf-8")


def write_metadata(clip: dict, index: int, video: dict, path: Path):
    """Paste-ready title and description for the YouTube upload form."""
    title = clip.get("title_te") or clip.get("title_en") or f"{video['title']} | Short {index}"
    if len(title) > 95:
        title = title[:92].rstrip() + "..."

    is_grace = channel.is_grace_source(video)
    tags = [
        str(tag).strip() for tag in (clip.get("hashtags") or [])
        if str(tag).strip() and (is_grace or str(tag).strip().casefold() != "#gracechurch")
    ]
    standard_tags = ["#TeluguChristian", "#TeluguSermon", "#Shorts",
                     "#JesusChrist", "#Bible"]
    if is_grace:
        standard_tags.insert(0, "#GraceChurch")
    for tag in standard_tags:
        if tag.lower() not in [t.lower() for t in tags]:
            tags.append(tag)

    body = clip.get("description_te") or clip.get("hook_te") or ""
    question = normalise_engagement_question(clip.get("engagement_question_te"))
    separator = "&" if "?" in video["url"] else "?"
    timestamped = f"{video['url']}{separator}t={int(clip['start'])}s"
    source_name, source_channel_url = channel.source_attribution(video)

    description = [
        title,
        "",
        body.strip(),
        "",
        question,
        "👇 మీ సమాధానాన్ని కామెంట్‌లో పంచుకోండి.",
    ]
    if clip.get("verse"):
        description += ["", f"\U0001F4D6 {clip['verse']}"]
    description += [
        "",
        "\U0001F3AC పూర్తి సందేశం ఇక్కడ చూడండి / Watch the full message:",
        timestamped,
        f"({video['title']})",
        "",
        f"📺 Source channel: {source_name}",
        source_channel_url,
        "",
        " ".join(tags),
    ]

    reference = [
        "",
        "=" * 60,
        "REFERENCE - not for upload",
        "=" * 60,
        f"Moment : {fmt_ts(clip['start'])} - {fmt_ts(clip['end'])} ({clip['duration']:.0f}s)",
        f"Score  : {clip.get('score', 0):.0f}/10",
        f"Why    : {clip.get('reason', '')}",
        f"Hook   : {clip.get('hook_te', '')}",
        f"English: {clip.get('title_en', '')}",
    ]
    text = "\n".join([
        "=" * 60, "TITLE (paste into the title box)", "=" * 60, title, "",
        "=" * 60, "DESCRIPTION (paste into the description box)", "=" * 60,
        *description, *reference, "",
    ])
    path.write_text(text, encoding="utf-8")


def pick_workspace(video: dict, args) -> tuple:
    """Where this sermon is built, and where it finally belongs."""
    final_dir = storage.video_dir(Path(args.out_dir), video)
    if not args.stage:
        return final_dir, final_dir
    if final_dir.exists() and any(final_dir.iterdir()):
        print("  destination already holds work, resuming there instead of staging")
        return final_dir, final_dir
    return storage.video_dir(Path(args.stage_dir), video), final_dir


def publish(out_dir: Path, final_dir: Path):
    if out_dir == final_dir:
        return
    print(f"\n  Moving {out_dir.name} to {final_dir.parent}")
    moved = storage.publish(out_dir, final_dir)
    print(f"  moved {moved} file(s)")


def process(video: dict, args, key) -> list:
    print("\n" + "=" * 62)
    print(f"SERMON: {video['title']}")
    print(f"  {video['url']}  ({video['duration'] / 60:.0f} min)")
    print("=" * 62)

    out_dir, final_dir = pick_workspace(video, args)
    work = storage.work_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    storage.write_marker(out_dir, video)
    print(f"  folder: {out_dir}" if out_dir == final_dir
          else f"  staging: {out_dir}\n  will move to: {final_dir}")

    print("\n[1/5] Downloading")
    try:
        source = channel.download(video, out_dir, min_height=args.min_height,
                                  allow_low=args.allow_low_quality)
    except channel.LowQuality as low:
        print(f"  SKIPPED: best obtainable is {low.height}p, below the required "
              f"{low.required}p.")
        print("  Shorts would be visibly soft, so nothing was cut. To fix this:")
        print("    - log into YouTube in Firefox, then add --cookies-from-browser firefox")
        print("    - or export cookies.txt and add --cookies cookies.txt")
        print("    - or accept it for now with --allow-low-quality")
        return []
    info = probe_video(source)
    print(f"  {info['width']}x{info['height']}  {info['duration'] / 60:.1f} min")

    print("\n[2/5] Extracting audio")
    audio = tr.extract_audio(source, work / "audio.wav")

    print(f"\n[3/5] Transcribing Telugu with {args.asr_model}")
    asr = Gemini(key, model=args.asr_model)
    segments, complete = tr.transcribe(
        audio, cache_path=out_dir / storage.TRANSCRIPT_JSON, gemini=asr,
        total_duration=info["duration"], chunk_dir=work / "chunks",
    )
    if not segments:
        print("  no speech transcribed, skipping this sermon")
        return []
    if not complete:
        # Cutting from a partial transcript would silently miss whole stretches of
        # the sermon, so stop here and let a later run finish the missing chunks.
        print("  stopping before selection so no moments are missed")
        return []

    write_transcript(segments, video, info, out_dir / storage.TRANSCRIPT_TXT)

    moments_path = out_dir / storage.MOMENTS_JSON
    if args.render_existing:
        if not moments_path.exists():
            raise RuntimeError(f"--render-existing needs existing picks at {moments_path}")
        try:
            clips = json.loads(moments_path.read_text(encoding="utf-8")).get("clips") or []
        except (json.JSONDecodeError, AttributeError):
            clips = []
        if not clips:
            raise RuntimeError(f"no valid clips found in {moments_path}")
        print(f"\n[4/5] Reusing {len(clips)} existing moment(s); selection is unchanged")
    else:
        picker = build_picker(args.picker, key, model=args.picker_model)
        print(f"\n[4/5] Selecting moments with {args.picker} ({picker.model}), want {args.count}")
        clips = MomentFinder(picker).find(segments, want=args.count)
        if not clips:
            print("  nothing strong enough found in this sermon")
            return []

    print(f"\n  Picked {len(clips)} moment(s):")
    for i, clip in enumerate(clips, 1):
        print(f"   {i}. {fmt_ts(clip['start'])}-{fmt_ts(clip['end'])} "
              f"({clip['duration']:.0f}s) score {clip['score']:.0f}/10")
        print(f"      {clip.get('reason', '')}")
        if clip.get("title_te"):
            print(f"      title: {clip['title_te']}")

    if not args.render_existing:
        moments_path.write_text(
            json.dumps({"video": video, "clips": clips}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    if args.analyze_only:
        publish(out_dir, final_dir)
        print(f"\n  --analyze-only: stopping. Picks saved to "
              f"{final_dir / storage.MOMENTS_JSON}")
        return clips

    print("\n[5/5] Rendering vertical shorts")
    # Nothing existing is ever deleted. Names are deterministic (short_01, short_02...)
    # so a re-run overwrites those same files in place.
    rendered = []
    for i, clip in enumerate(clips, 1):
        name = f"short_{i:02d}"
        out_path = out_dir / f"{name}.mp4"

        ass_path = None
        if args.captions != "none":
            # Re-read this clip in short, audio-anchored windows. Never fall back to
            # whole-sermon timestamps: those can drift by seconds.
            caption_segments = tr.transcribe_clip(
                audio, clip["start"], clip["end"], asr,
                cache_path=work / f"{name}_captions.json",
            )
            if caption_segments:
                print(f"      captions aligned from short audio windows "
                      f"({len(caption_segments)} sentences)")
            else:
                print("      caption alignment incomplete; skipping this Short rather "
                      "than burning captions that may not match the audio")
                continue

            ass_path = build_ass(
                caption_segments, clip["start"], clip["end"], work / f"{name}.ass",
                style=args.captions, font=args.font or DEFAULT_FONT,
                position=args.caption_pos, top_offset_px=args.caption_top_offset,
            )
            if not ass_path.read_text(encoding="utf-8").count("Dialogue"):
                print("      (no transcript in range, rendering without captions)")
                ass_path = None

        print(f"  {i}/{len(clips)} {fmt_ts(clip['start'])} -> {out_path.name}")
        try:
            render_short(
                source, out_path, start=clip["start"], duration=clip["duration"],
                video_info=info, ass_path=ass_path, layout=args.layout,
                focus=args.focus, zoom=args.zoom, crf=args.crf,
            )
        except RuntimeError as exc:
            print(f"      render failed: {exc}")
            continue

        write_metadata(clip, i, video, out_dir / f"{name}.txt")
        rendered.append(out_path)
        print(f"      done ({out_path.stat().st_size / (1024 * 1024):.1f} MB)")

    (out_dir / storage.DONE_MARKER).write_text(json.dumps({
        "video": video,
        "picked": len(clips),
        "rendered": len(rendered),
        "finished": datetime.now().isoformat(timespec="seconds"),
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    publish(out_dir, final_dir)
    print(f"\n  Output: {final_dir}")
    return rendered


def main():
    args = parse_args()
    load_env()
    require_tool("ffmpeg")
    require_tool("ffprobe")
    channel.set_cookies(args.cookies, args.cookies_from_browser)

    if args.list:
        sermons = channel.list_sermons(limit=30, min_minutes=args.min_minutes)
        print(f"\nRecent sermons on {channel.CHANNEL_URL} (>= {args.min_minutes:.0f} min):\n")
        for i, s in enumerate(sermons, 1):
            print(f"{i:2d}. {s['duration'] / 60:5.0f} min  {s['url']}")
            print(f"     {s['title']}")
        return

    out_root = storage.resolve_root(args.out_dir)
    args.out_dir = str(out_root)

    if args.check_names or args.fix_names:
        entries = naming.report(out_root)
        if args.fix_names:
            naming.fix(out_root, entries)
            naming.report(out_root)
        return

    key = gemini_key(args.api_key)

    stage_root = None
    if args.stage:
        stage_root = storage.resolve_staging(args.stage_dir)
        args.stage_dir = str(stage_root)

    videos = resolve_videos(args)
    if not args.url and not args.redo:
        pending = [v for v in videos if not already_done(v, out_root, args.count)]
        skipped = len(videos) - len(pending)
        if skipped:
            print(f"Skipping {skipped} sermon(s) already finished. Use --redo to redo them.")
        videos = pending

    print(f"Processing {len(videos)} sermon(s), up to {args.count} shorts each.")
    print(f"  storage -> {out_root}  (one folder per video)")
    if stage_root:
        print(f"  staging -> {stage_root}")
    print(f"  captions -> {args.caption_pos}")

    started = datetime.now()
    total = 0
    done, empty, failed = [], [], []

    for position, video in enumerate(videos, 1):
        print(f"\n########## {position}/{len(videos)} "
              f"(elapsed {str(datetime.now() - started).split('.')[0]}) ##########")
        try:
            made = process(video, args, key)
            total += len(made)
            (done if made else empty).append(video)
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            print(f"\nERROR on {video.get('url')}: {type(exc).__name__}: {exc}")
            failed.append((video, f"{type(exc).__name__}: {exc}"))

    print("\n" + "=" * 62)
    print(f"FINISHED in {str(datetime.now() - started).split('.')[0]} - "
          f"{total} short(s) under {out_root}")
    print(f"  completed : {len(done)}")
    print(f"  no output : {len(empty)}  (incomplete transcript or nothing strong enough)")
    print(f"  errored   : {len(failed)}")
    for video in empty:
        print(f"    unfinished: {video['url']}  {video['title'][:50]}")
    for video, why in failed:
        print(f"    error: {video['url']}  {why[:70]}")
    if empty or failed:
        print("\n  Re-run the same command to pick these up - transcripts resume"
              " chunk by chunk, finished sermons are skipped.")
    print("=" * 62)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted.")
        sys.exit(130)

"""One command from a YouTube URL to finished, branded Shorts.

  probe -> download -> transcribe -> check coverage -> recover gaps ->
  pick moments -> caption each pick -> tighten + render

Each step is resumable and skipped when its output already exists, so a run killed by
a quota cap, a dropped connection or a drive hiccup is simply re-run with the same
command. Gemini model choice is automatic: the first model that answers a probe call is
used, and the chain moves to the next one when a step fails on quota.

Coverage checking is not optional. Gemini's 300-second replies regularly compress the
timeline and drop whole minutes of speech while still returning "complete". The chain
refuses to pick moments from a transcript with unrecovered gaps.

All working files (audio, chunk caches, caption caches) live on local disk under
_staging. Only finished outputs are copied to the storage drive, which has thrown I/O
device errors on exactly those intermediate writes.
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import channel
import coverage
import grace_shorts as core
import music_match
import storage
import transcribe as tr
from llm import Gemini
from moments import MomentFinder
from util import fmt_ts, probe_video, require_tool

# Preferred order. Flash-lite models are the most generous on free quota, so they come
# first; the probe skips anything that is capped or overloaded right now.
MODEL_ORDER = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-3.5-flash",
    "gemini-3-flash-preview",
    "gemini-3.6-flash",
    "gemini-flash-latest",
]

LOCAL_STAGE = Path(__file__).resolve().parent.parent / "_staging"
# The default bed is composed by compose_bed.py: an original worship-style pad,
# synthesised from scratch, so there is nothing to license and nothing a copyright
# claim can attach to. It is regenerated here if missing.
MUSIC_DIR = Path(__file__).resolve().parent.parent / "_analysis" / "music"
DEFAULT_MUSIC = MUSIC_DIR / "sovereign_worship_D.wav"


def ensure_default_music() -> Path:
    if DEFAULT_MUSIC.is_file():
        return DEFAULT_MUSIC
    say("music", "composing the default worship bed")
    subprocess.run([sys.executable, str(Path(__file__).with_name("compose_bed.py")),
                    "--out", str(DEFAULT_MUSIC), "--seconds", "150", "--key", "D",
                    "--mood", "worship", "--bpm", "66"], check=True)
    return DEFAULT_MUSIC


def say(step: str, message: str) -> None:
    # Windows consoles default to cp1252, which cannot encode Telugu or emoji. Writing
    # UTF-8 bytes straight to the buffer keeps a title from killing the whole run.
    line = f"[{step}] {message}\n"
    try:
        sys.stdout.buffer.write(line.encode("utf-8"))
        sys.stdout.flush()
    except (AttributeError, ValueError):
        print(line.encode("ascii", "replace").decode("ascii"), end="", flush=True)


def pick_model(keys, preferred: str | None) -> str:
    """The first model that answers a tiny text call right now."""
    order = ([preferred] if preferred else []) + [m for m in MODEL_ORDER if m != preferred]
    for model in order:
        try:
            Gemini(keys, model=model).generate("Reply with the single word ok.",
                                               json_out=False, max_output_tokens=5)
            say("model", f"using {model}")
            return model
        except Exception as exc:
            say("model", f"{model} unavailable: {str(exc).splitlines()[0][:80]}")
    sys.exit("ERROR: no Gemini model is answering; try again later")


def next_model(current: str) -> str | None:
    if current not in MODEL_ORDER:
        return MODEL_ORDER[0]
    index = MODEL_ORDER.index(current) + 1
    return MODEL_ORDER[index] if index < len(MODEL_ORDER) else None


def with_fallback(step: str, keys, model: str, action):
    """Run action(asr) and move down the model list on quota or overload errors."""
    while model:
        try:
            return action(Gemini(keys, model=model)), model
        except Exception as exc:
            text = str(exc)
            if any(k in text for k in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE")):
                following = next_model(model)
                say(step, f"{model} capped, "
                          f"{'switching to ' + following if following else 'no models left'}")
                model = following
                continue
            raise
    raise RuntimeError(f"{step}: every model is capped or overloaded")


def sync_back(local: Path, folder: Path, names) -> None:
    for name in names:
        src = local / name
        if src.is_file():
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, folder / name)


# Exit status meaning "stopped because Gemini quota ran out; progress is cached, re-run
# later". Batch runners use it to stop instead of burning through the next videos.
QUOTA_EXIT = 75


def main() -> int:
    p = argparse.ArgumentParser(description="URL -> finished Shorts, resumable.")
    p.add_argument("url")
    p.add_argument("--out-dir", default=None, help="storage root (default: project primary)")
    p.add_argument("--count", type=int, default=4, help="shorts to pick (default 4)")
    p.add_argument("--model", default=None, help="prefer this Gemini model first")
    p.add_argument("--brand-top", default=None,
                   help="series label on every frame; default taken from the title")
    p.add_argument("--brand-bottom", default=None,
                   help="credit line; default is the source channel name")
    p.add_argument("--music", default=None,
                   help="fixed background bed for every short; default is the composed "
                        "worship pad, unless --match-music is on")
    p.add_argument("--match-music", action="store_true", default=True,
                   help="compose a bed per short to fit its words (default on)")
    p.add_argument("--no-match-music", dest="match_music", action="store_false",
                   help="use one fixed bed for every short instead")
    p.add_argument("--music-db", type=float, default=-24.0)
    p.add_argument("--zoom", type=float, default=1.20)
    p.add_argument("--captions", default="highlight", choices=["highlight", "plain", "none"])
    p.add_argument("--analyze-only", action="store_true", help="stop after picking")
    p.add_argument("--transcript-only", action="store_true",
                   help="stop after the gap-free transcript; no picking or rendering "
                        "(accepts a low-resolution source, since only audio is used)")
    p.add_argument("--allow-low-quality", action="store_true")
    p.add_argument("--cookies-from-browser", default="firefox")
    args = p.parse_args()

    if args.transcript_only:
        args.allow_low_quality = True
    require_tool("ffmpeg")
    require_tool("ffprobe")
    core.load_env()
    keys = core.gemini_key()
    if args.music is None:
        args.music = str(ensure_default_music())
    channel.set_cookies(from_browser=args.cookies_from_browser)

    # --- 1. probe -----------------------------------------------------------------------
    video = channel.probe_url(args.url)
    say("probe", f"{video['title']}  ({video['duration'] / 60:.0f} min, {video['channel']})")
    root = storage.resolve_root(args.out_dir)
    folder = storage.video_dir(root, video)
    folder.mkdir(parents=True, exist_ok=True)
    work = storage.work_dir(folder)
    work.mkdir(parents=True, exist_ok=True)
    storage.write_marker(folder, video)
    say("probe", f"folder {folder}")

    # --- 2. download -------------------------------------------------------------------
    source = folder / storage.VIDEO_NAME
    if source.is_file():
        say("download", "video.mp4 already present")
    else:
        try:
            source = channel.download(video, folder, allow_low=args.allow_low_quality)
        except channel.LowQuality as low:
            sys.exit(f"ERROR: best available is {low.height}p, below {low.required}p. "
                     f"Re-run with --allow-low-quality to accept it.")
    info = probe_video(source)
    duration = info["duration"]
    say("download", f"{info['width']}x{info['height']}  {fmt_ts(duration)}")

    # --- 3. transcribe (on local disk) -------------------------------------------------
    local = LOCAL_STAGE / folder.name
    local_work = local / storage.WORK_SUBDIR
    local_work.mkdir(parents=True, exist_ok=True)
    audio = tr.extract_audio(source, local_work / "audio.wav")
    chunks = local_work / "chunks"
    chunks.mkdir(exist_ok=True)
    if (work / "chunks").is_dir():
        for cached in (work / "chunks").glob("c300_*.json"):
            if not (chunks / cached.name).exists():
                shutil.copyfile(cached, chunks / cached.name)
    shutil.copyfile(folder / storage.VIDEO_MARKER, local / storage.VIDEO_MARKER)
    if (folder / storage.TRANSCRIPT_JSON).is_file() and not (local / storage.TRANSCRIPT_JSON).is_file():
        shutil.copyfile(folder / storage.TRANSCRIPT_JSON, local / storage.TRANSCRIPT_JSON)

    model = pick_model(keys, args.model)

    def do_transcribe(asr):
        return tr.transcribe(audio, local / storage.TRANSCRIPT_JSON, asr, duration, chunks)

    (segments, complete), model = with_fallback("transcribe", keys, model, do_transcribe)
    (work / "chunks").mkdir(exist_ok=True)
    for c in chunks.glob("c300_*.json"):
        shutil.copyfile(c, work / "chunks" / c.name)
    if not complete:
        sync_back(local, folder, [storage.TRANSCRIPT_JSON])
        say("transcribe", "transcript incomplete; chunk caches saved. Re-run the same command.")
        return QUOTA_EXIT
    say("transcribe", f"{len(segments)} segments")

    # --- 4. coverage check and recovery -----------------------------------------------
    holes = coverage.report(local, duration, coverage.MIN_GAP)
    if holes:
        say("coverage", f"{len(holes)} stretch(es) of lost speech; recovering")

        def do_recover(asr):
            coverage.recover(local, duration, holes, asr.model, 1.0)
            return coverage.report(local, duration, coverage.MIN_GAP)

        remaining, model = with_fallback("coverage", keys, model, do_recover)
        if remaining:
            sync_back(local, folder, [storage.TRANSCRIPT_JSON, storage.TRANSCRIPT_TXT])
            say("coverage", f"{len(remaining)} gap(s) still open; recovery windows cached. Re-run.")
            return QUOTA_EXIT
    segments = json.loads((local / storage.TRANSCRIPT_JSON).read_text(encoding="utf-8"))["segments"]
    core.write_transcript(segments, video, {"duration": duration}, local / storage.TRANSCRIPT_TXT)
    sync_back(local, folder, [storage.TRANSCRIPT_JSON, storage.TRANSCRIPT_TXT])
    say("coverage", f"transcript complete and gap-free: {len(segments)} segments")
    if args.transcript_only:
        say("done", f"transcript saved to {folder / storage.TRANSCRIPT_TXT}")
        return 0

    # --- 5. pick moments ---------------------------------------------------------------
    moments_path = folder / storage.MOMENTS_JSON
    if moments_path.is_file():
        clips = json.loads(moments_path.read_text(encoding="utf-8")).get("clips") or []
        say("pick", f"{len(clips)} existing pick(s) reused")
    else:
        def do_pick(asr):
            found = MomentFinder(asr).find(segments, want=args.count)
            # A picker returning nothing for whole windows is a swallowed failure;
            # treat a thin result as a reason to try another model.
            if len(found) < max(2, args.count // 2):
                raise RuntimeError("429 picker returned too few candidates")
            return found

        clips, model = with_fallback("pick", keys, model, do_pick)
        moments_path.write_text(json.dumps({"video": video, "clips": clips},
                                           ensure_ascii=False, indent=2), encoding="utf-8")
    for i, c in enumerate(clips, 1):
        say("pick", f"{i}. {fmt_ts(c['start'])}-{fmt_ts(c['end'])} ({c['duration']:.0f}s) "
                    f"score {c.get('score', '?')}  {c.get('title_te', '')[:48]}")
    if args.analyze_only:
        say("done", f"picks saved to {moments_path}")
        return 0

    # --- 6. captions per pick ----------------------------------------------------------
    if args.captions != "none":
        for i, c in enumerate(clips, 1):
            cache = work / f"short_{i:02d}_captions.json"
            local_cache = local_work / cache.name
            if cache.is_file() and not local_cache.is_file():
                shutil.copyfile(cache, local_cache)
            if local_cache.is_file():
                continue

            def do_caps(asr, c=c, lc=local_cache):
                got = tr.transcribe_clip(audio, c["start"], c["end"], asr, cache_path=lc)
                if not got:
                    raise RuntimeError("429 caption window returned nothing")
                return got

            cards, model = with_fallback("captions", keys, model, do_caps)
            shutil.copyfile(local_cache, cache)
            say("captions", f"short_{i:02d}: {len(cards)} cards")

    # --- 7. tighten + render -----------------------------------------------------------
    brand_top = args.brand_top
    if brand_top is None:
        brand_top = video["title"].split("||")[0].split("|")[0].strip()[:40]
    brand_bottom = args.brand_bottom or channel.source_attribution(video)[0]
    render_out = local / "render"
    render_out.mkdir(exist_ok=True)
    shutil.copyfile(moments_path, local / storage.MOMENTS_JSON)
    made = []
    for i in range(1, len(clips) + 1):
        name = f"short_{i:02d}_final.mp4"
        if (folder / name).is_file():
            say("render", f"{name} already present")
            made.append(folder / name)
            continue

        # Music matched to this clip's own words: the model picks mood/key/tempo from
        # the transcript, compose_bed.py synthesises it. Original audio, claim-proof.
        clip_music, clip_db = args.music, args.music_db
        if args.match_music:
            c = clips[i - 1]
            text = tr.text_in_range(segments, c["start"], c["end"])
            plan = music_match.plan_for(text, Gemini(keys, model=model),
                                        local_work / f"short_{i:02d}_music.json")
            bed = music_match.compose(plan, c["end"] - c["start"],
                                      local_work / f"short_{i:02d}_bed.wav")
            clip_music, clip_db = str(bed), music_match.bed_db(plan, args.music_db)
            say("music", f"short_{i:02d}: {plan['mood']} in {plan['key']}, "
                         f"{plan['bpm']} bpm, {clip_db:.0f} dB  - {plan['reason'][:70]}")
        # tighten.py reads audio.wav and the caption caches from the folder it is given,
        # so point it at the local stage, which holds both plus the picks.
        cmd = [sys.executable, str(Path(__file__).with_name("tighten.py")),
               "--folder", str(local), "--source", str(source), "--clip", str(i),
               "--layout", "blur", "--zoom", f"{args.zoom}",
               "--captions", args.captions, "--caption-pos", "top",
               "--brand-top", brand_top, "--brand-bottom", brand_bottom,
               "--out-dir", str(render_out), "--out-name", name, "--force"]
        if clip_music and Path(clip_music).is_file():
            cmd += ["--music", clip_music, "--music-db", f"{clip_db}"]
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            say("render", f"{name} FAILED:\n{proc.stdout[-800:]}\n{proc.stderr[-800:]}")
            continue
        shutil.copyfile(render_out / name, folder / name)
        made.append(folder / name)
        say("render", f"{name} ok")

    say("done", f"{len(made)}/{len(clips)} shorts in {folder}")
    return 0 if len(made) == len(clips) else 2


if __name__ == "__main__":
    try:
        try:
            raise SystemExit(main())
        except RuntimeError as exc:
            if "capped or overloaded" not in str(exc):
                raise
            print(f"{exc}. Progress is cached; re-run later.")
            raise SystemExit(QUOTA_EXIT)
    except KeyboardInterrupt:
        print("\nInterrupted. Re-run the same command to resume.")
        raise SystemExit(130)

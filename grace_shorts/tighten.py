"""Remove dead air inside a chosen moment and re-render the Short.

The picker chooses a moment on meaning, not on pacing, so a good clip can still carry
several seconds of silence. Reference channels cut those pauses out and join the pieces,
which is why their Shorts feel continuous. This does the same thing:

  1. Measure the speech envelope of the master 16 kHz WAV inside the clip.
  2. Shorten every pause past MIN_GAP down to KEEP_SECONDS, and drop dead air at the
     very start and end of the clip.
  3. Re-render in one ffmpeg pass: trim/concat the kept pieces, reframe, brand, fade.

Three layouts are available. `blur` and `crop` reuse the main renderer (blur gets a
cleaned backdrop by default, see clean_blur_graph). `portrait` is a true
landscape-to-portrait fill with optional speaker tracking.

Caption timings, when used, are remapped through the same splice map rather than
re-transcribed, so every card stays the verbatim transcript sentence it was, at the time
it is now spoken, and no Gemini quota is spent.

Existing shorts are never overwritten: output goes to <name>_tight.mp4 unless --out-name
says otherwise, and --out-dir can send it to a different drive entirely.
"""

import argparse
import array
import json
import math
import re
import subprocess
import sys
import wave
from pathlib import Path

import storage
from captions import build_ass
from captions import DEFAULT_FONT
from render import FPS, OUT_H, OUT_W, SHARPEN, _video_graph, fonts_dir
from util import ffmpeg_path_arg, fmt_ts, probe_video, run

FRAME_SECONDS = 0.05
# Speech is normalised to this, YouTube's target, so a bed level can be expressed as
# decibels below the speech rather than as a raw gain on whatever file was supplied.
SPEECH_LUFS = -14.0
OUT_AUDIO_RATE = 48000
# A pause shorter than this is normal speech rhythm and is left alone.
MIN_GAP = 0.35
# What a shortened pause becomes. Enough to keep the sentence break audible. It is split
# unevenly on purpose: a word's last syllable often trails off below the pause threshold,
# so more of the pause is kept on the side where speech just stopped. Losing that tail is
# what makes an otherwise clean cut sound like a chopped word.
KEEP_SECONDS = 0.18
PAUSE_KEEP_AFTER = 0.13
PAUSE_KEEP_BEFORE = KEEP_SECONDS - PAUSE_KEEP_AFTER
# Dead air at the clip edges is removed outright, leaving only this much lead-in.
EDGE_KEEP = 0.06
# The very last word gets a wider margin, because nothing follows it to mask a clip.
TAIL_KEEP = 0.5
# Level below the clip's own speech level that counts as a pause.
DROP_DB = 14.0
# Below this total saving the clip is already paced well, so re-encoding it would only
# cost quality for no gain.
MIN_SAVING = 0.4
# This channel's lower-third name banner sits below roughly this line of a 1080-high
# frame, so a portrait crop of at most this height leaves the banner out.
BANNER_FREE_HEIGHT = 896

# Speaker tracking. The stage is a plain blue curtain, so anything that is not
# blue-dominant is the speaker: skin and a light shirt both carry red at or above blue.
TRACK_W, TRACK_H = 240, 135
TRACK_ROWS = 0.8
# Below this much non-curtain mass he has walked out of the camera's view.
TRACK_MIN_MASS = 2600
# How often to sample his position inside a piece.
TRACK_EVERY = 2.0


# --- pause detection ------------------------------------------------------------------

def _envelope(audio_path: Path, start: float, end: float):
    """Per-frame dBFS levels for the clip range of the master mono WAV."""
    with wave.open(str(audio_path), "rb") as handle:
        rate = handle.getframerate()
        if handle.getsampwidth() != 2 or handle.getnchannels() != 1:
            raise RuntimeError("master audio must be 16-bit mono PCM")
        handle.setpos(max(0, min(handle.getnframes(), int(round(start * rate)))))
        raw = handle.readframes(max(0, int(round((end - start) * rate))))

    samples = array.array("h")
    samples.frombytes(raw)
    step = max(1, int(rate * FRAME_SECONDS))
    levels = []
    for index in range(0, max(0, len(samples) - step + 1), step):
        window = samples[index:index + step]
        mean_square = sum(value * value for value in window) / len(window)
        rms = math.sqrt(mean_square)
        levels.append(20 * math.log10(rms / 32768.0) if rms > 0 else -120.0)
    return levels


def find_pauses(audio_path: Path, start: float, end: float) -> list:
    """Pauses inside the clip, in absolute sermon time."""
    levels = _envelope(audio_path, start, end)
    if not levels:
        return []
    ordered = sorted(levels)
    speech = ordered[int(len(ordered) * 0.75)]
    threshold = speech - DROP_DB

    pauses = []
    run_start = None
    for index, level in enumerate(levels):
        if level < threshold:
            if run_start is None:
                run_start = index
        elif run_start is not None:
            pauses.append((run_start, index))
            run_start = None
    if run_start is not None:
        pauses.append((run_start, len(levels)))

    out = []
    for first, last in pauses:
        a = start + first * FRAME_SECONDS
        b = start + last * FRAME_SECONDS
        if b - a >= MIN_GAP:
            out.append((round(a, 3), round(b, 3)))
    return out


def plan_segments(start: float, end: float, pauses: list, drop: list = ()) -> list:
    """Kept pieces of the clip after shortening pauses, trimming edges, and dropping
    any explicitly excluded ranges (for example where the speaker leaves frame)."""
    removals = [(max(start, a), min(end, b)) for a, b in drop
                if min(end, b) > max(start, a)]

    for a, b in pauses:
        if a <= start + 0.08:
            cut_to = min(b, end) - EDGE_KEEP
            if cut_to > start:
                removals.append((start, cut_to))
        elif b >= end - 0.08:
            cut_from = max(start, a + TAIL_KEEP)
            if cut_from < end:
                removals.append((cut_from, end))
        else:
            inner_a = a + PAUSE_KEEP_AFTER
            inner_b = b - PAUSE_KEEP_BEFORE
            if inner_b > inner_a:
                removals.append((inner_a, inner_b))

    segments = []
    cursor = start
    for a, b in sorted(removals):
        if a > cursor:
            segments.append((cursor, a))
        cursor = max(cursor, b)
    if cursor < end:
        segments.append((cursor, end))
    return [(round(a, 3), round(b, 3)) for a, b in segments if b - a > 0.05]


def remap(t: float, segments: list) -> float:
    """Absolute sermon time -> time in the tightened clip."""
    elapsed = 0.0
    for a, b in segments:
        if t < a:
            return round(elapsed, 3)
        if t <= b:
            return round(elapsed + (t - a), 3)
        elapsed += b - a
    return round(elapsed, 3)


def remap_segments(caption_segments: list, segments: list) -> list:
    """Caption sentences with their times moved onto the tightened timeline."""
    kept_start = segments[0][0]
    kept_end = segments[-1][1]
    out = []
    for item in caption_segments:
        a = max(float(item["start"]), kept_start)
        b = min(float(item["end"]), kept_end)
        if b <= a:
            continue
        new_a = remap(a, segments)
        new_b = remap(b, segments)
        if new_b - new_a < 0.2:
            continue
        out.append({"start": new_a, "end": new_b, "text": item["text"]})
    return out


# --- music --------------------------------------------------------------------------

def measure_lufs(path: Path):
    """Integrated loudness of an audio file as it will enter the mix, or None.

    Measured after the same stereo upmix the render applies: a mono file duplicated to
    two channels reads 3 LU hotter, and the bed level is set from this number.
    """
    proc = subprocess.run([
        "ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
        "-af", "aformat=channel_layouts=stereo,ebur128=framelog=quiet", "-f", "null", "-",
    ], capture_output=True, text=True, encoding="utf-8", errors="replace")
    found = re.findall(r"I:\s*(-?[0-9.]+)\s*LUFS", (proc.stderr or "") + (proc.stdout or ""))
    return float(found[-1]) if found else None


LOUDNORM_TARGET = f"loudnorm=I={SPEECH_LUFS:.0f}:TP=-1.5:LRA=11"


def speech_audio_chains(segments: list, clip_start: float) -> tuple[list, str]:
    """Per-piece audio trims plus the concat that joins them into [acat].

    Shared by the measurement pass and the render so both hear exactly the same audio.
    """
    chains = []
    labels = []
    for index, (a, b) in enumerate(segments):
        rel_a = max(0.0, a - clip_start)
        rel_b = max(rel_a, b - clip_start)
        piece = rel_b - rel_a
        chains.append(
            f"[0:a]atrim=start={rel_a:.3f}:end={rel_b:.3f},asetpts=PTS-STARTPTS,"
            # Short edge fades stop a spliced join from clicking.
            f"afade=t=in:st=0:d=0.012,"
            f"afade=t=out:st={max(0.0, piece - 0.012):.3f}:d=0.012[a{index}]")
        labels.append(f"[a{index}]")
    concat = f"{''.join(labels)}concat=n={len(segments)}:v=0:a=1[acat]"
    return chains, concat


def measure_speech_loudnorm(source: Path, segments: list) -> dict | None:
    """First pass of two-pass loudnorm on the tightened speech.

    Single-pass loudnorm normalises with a sliding window and, on a 20-40 s clip of a
    quiet speaker, lands 1-2.5 LU under target (measured -15.3 to -16.6 LUFS on
    finals). Feeding the measured values back with linear=true gives a plain gain and
    lands within 0.2 LU. Returns None if the measurement cannot be read.
    """
    clip_start = segments[0][0]
    span = segments[-1][1] - clip_start
    chains, concat = speech_audio_chains(segments, clip_start)
    graph = ";".join(chains + [concat, f"[acat]{LOUDNORM_TARGET}:print_format=json"])
    proc = subprocess.run([
        "ffmpeg", "-hide_banner", "-nostats", "-vn",
        "-ss", f"{clip_start:.3f}", "-t", f"{span + 1.0:.3f}", "-i", str(source),
        "-filter_complex", graph, "-f", "null", "-",
    ], capture_output=True, text=True, encoding="utf-8", errors="replace")
    text = (proc.stderr or "") + (proc.stdout or "")
    found = dict(re.findall(
        r'"(input_i|input_tp|input_lra|input_thresh|target_offset)"\s*:\s*"(-?[0-9.]+)"',
        text))
    needed = ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")
    if not all(k in found for k in needed):
        return None
    values = {k: float(found[k]) for k in needed}
    # loudnorm reports -inf / huge negatives for silence; refuse those rather than
    # applying an absurd gain.
    if values["input_i"] < -70 or values["input_thresh"] < -120:
        return None
    return values


def speech_loudnorm_filter(measured: dict | None) -> str:
    """The loudnorm stage: two-pass when a measurement exists, else single-pass."""
    if not measured:
        return LOUDNORM_TARGET
    return (f"{LOUDNORM_TARGET}:measured_I={measured['input_i']:.2f}"
            f":measured_TP={measured['input_tp']:.2f}"
            f":measured_LRA={measured['input_lra']:.2f}"
            f":measured_thresh={measured['input_thresh']:.2f}"
            f":offset={measured['target_offset']:.2f}:linear=true")


def music_gain(path: Path, below_speech_db: float) -> float:
    """Gain that puts a bed the requested number of decibels under the speech.

    Measuring first makes the setting mean the same thing for any track, instead of
    depending on how hot the supplied file happens to be.
    """
    measured = measure_lufs(path)
    target = SPEECH_LUFS + below_speech_db
    if measured is None:
        print("      could not measure the bed's loudness, using the value as raw gain")
        return below_speech_db
    return target - measured


# --- speaker tracking (portrait layout) ---------------------------------------------

def locate_speaker(source: Path, when: float, window_fraction: float):
    """Where the speaker is across the frame at one instant, as (centre, mass)."""
    proc = subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-ss", f"{when:.3f}", "-i", str(source),
        "-frames:v", "1", "-s", f"{TRACK_W}x{TRACK_H}",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ], capture_output=True)
    raw = proc.stdout
    if len(raw) < TRACK_W * TRACK_H * 3:
        return None, 0

    last_row = int(TRACK_H * TRACK_ROWS)
    scores = [0] * TRACK_W
    for y in range(last_row):
        row = y * TRACK_W * 3
        for x in range(TRACK_W):
            index = row + x * 3
            if raw[index + 2] <= raw[index] + 12:
                scores[x] += 1

    window = max(1, int(TRACK_W * window_fraction))
    running = sum(scores[:window])
    best_sum, best_x = running, 0
    for x in range(1, TRACK_W - window):
        running += scores[x + window - 1] - scores[x - 1]
        if running > best_sum:
            best_sum, best_x = running, x
    return (best_x + window / 2) / TRACK_W, sum(scores)


def plan_tracks(source: Path, segments: list, window_fraction: float,
                default_focus: float) -> list:
    """Speaker positions sampled across every kept piece, so the crop can pan."""
    tracks = []
    held = default_focus
    for a, b in segments:
        length = b - a
        count = max(2, int(math.ceil(length / TRACK_EVERY)) + 1)
        samples = []
        for step in range(count):
            local = length * step / (count - 1)
            centre, mass = locate_speaker(source, min(b - 0.05, a + local), window_fraction)
            if centre is not None and mass >= TRACK_MIN_MASS:
                held = centre
            samples.append((round(local, 3), round(held, 4)))
        tracks.append(samples)
    return tracks


def pan_expression(samples: list, crop_w: int, width: int) -> str:
    """A crop-x expression that eases between sampled speaker positions."""
    limit = max(0, width - crop_w)

    def to_x(centre: float) -> float:
        return max(0.0, min(float(limit), centre * width - crop_w / 2.0))

    times = [t for t, _ in samples]
    xs = [to_x(c) for _, c in samples]
    if len(samples) == 1:
        return f"{xs[0]:.1f}"

    expression = f"{xs[-1]:.1f}"
    for index in range(len(samples) - 2, -1, -1):
        span = max(0.001, times[index + 1] - times[index])
        ramp = (f"{xs[index]:.1f}+({xs[index + 1] - xs[index]:.1f})"
                f"*(t-{times[index]:.3f})/{span:.3f}")
        expression = f"if(lt(t\\,{times[index + 1]:.3f})\\,{ramp}\\,{expression})"
    return f"clip({expression}\\,0\\,{limit})"


# --- framing --------------------------------------------------------------------------

def fill_height(fill: float) -> int:
    """How much of the 1920-high canvas the video itself occupies."""
    value = int(round(OUT_H * max(0.3, min(1.0, float(fill)))))
    value -= value % 2
    return max(2, min(OUT_H, value))


def portrait_window(width: int, height: int, focus: float, crop_height: int,
                    crop_top: int, fill: float = 1.0):
    """Pixel geometry of the window cut out of the landscape frame."""
    crop_h = max(64, min(height, int(crop_height)))
    crop_h -= crop_h % 2
    crop_w = int(round(crop_h * OUT_W / fill_height(fill)))
    crop_w -= crop_w % 2
    if crop_w > width:
        crop_w = width - (width % 2)

    centre = max(0.0, min(1.0, focus)) * width
    x = int(round(centre - crop_w / 2))
    x = max(0, min(width - crop_w, x))
    x -= x % 2
    y = max(0, min(height - crop_h, int(crop_top)))
    y -= y % 2
    return crop_w, crop_h, x, y


def portrait_graph(width: int, height: int, focus: float, crop_height: int,
                   crop_top: int, input_label: str, fill: float = 1.0) -> str:
    crop_w, crop_h, x, y = portrait_window(width, height, focus, crop_height, crop_top, fill)
    return (
        f"[{input_label}]setpts=PTS-STARTPTS,"
        f"crop={crop_w}:{crop_h}:{x}:{y},"
        f"scale={OUT_W}:{fill_height(fill)}:flags=lanczos,{SHARPEN}"
    )


def clean_blur_graph(width: int, height: int, focus: float, zoom: float,
                     input_label: str) -> str:
    """The blur layout, but with the backdrop taken from above the lower third.

    render.py builds its backdrop from the whole frame, so the burned-in name banner
    shows up twice: sharp inside the video panel and blurred again in the band beneath
    it. Cropping the backdrop source above the banner leaves only the sharp one.
    """
    zoom = max(1.0, min(1.5, float(zoom)))
    foreground_w = int(round(OUT_W * zoom))
    foreground_w -= foreground_w % 2
    pan = max(0.0, min(1.0, focus))
    return (
        f"[{input_label}]setpts=PTS-STARTPTS,split=2[cbg][cfg];"
        f"[cbg]crop=iw:{BANNER_FREE_HEIGHT}:0:0,"
        f"scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=increase,"
        f"crop={OUT_W}:{OUT_H},gblur=sigma=30,eq=brightness=-0.12[cbgb];"
        f"[cfg]scale={foreground_w}:-2:flags=lanczos,{SHARPEN}[cfgs];"
        f"[cbgb][cfgs]overlay=(W-w)*{pan:.6f}:(H-h)/2"
    )


def brand_ass(top: str, bottom: str, duration: float, out_path: Path,
              font: str = "Nirmala UI") -> Path:
    """A persistent overlay naming the series and the church.

    Written as ASS rather than drawn with drawtext because Telugu needs complex text
    shaping to join consonant clusters. Spacing must stay 0: any letter spacing makes
    libass place glyphs individually, which splits Telugu conjuncts.
    """
    def escape(value: str) -> str:
        return value.replace("\\", "").replace("{", "").replace("}", "").strip()

    end = f"{int(duration // 3600)}:{int(duration % 3600 // 60):02d}:{duration % 60:05.2f}"
    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        "WrapStyle: 2",
        "ScaledBorderAndShadow: yes",
        f"PlayResX: {OUT_W}",
        f"PlayResY: {OUT_H}",
        "YCbCr Matrix: TV.709",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour,"
        " BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle,"
        " BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        # Series label, top right. Alignment 9 is top-right in ASS.
        f"Style: Series,{font},54,&H00FFFFFF&,&H00FFFFFF&,&H00000000&,&H64000000,"
        "-1,0,0,0,100,100,0,0,1,4,2,9,40,48,56,1",
        # Church credit, bottom centre, lighter weight so it stays secondary.
        f"Style: Credit,{font},42,&H00FFFFFF&,&H00FFFFFF&,&H00000000&,&H64000000,"
        "0,0,0,0,100,100,0,0,1,3,1,2,40,40,64,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    if top:
        lines.append(f"Dialogue: 0,0:00:00.00,{end},Series,,0,0,0,,"
                     f"{{\\fad(250,250)\\alpha&H20&}}{escape(top)}")
    if bottom:
        lines.append(f"Dialogue: 0,0:00:00.00,{end},Credit,,0,0,0,,"
                     f"{{\\fad(250,250)\\alpha&H40&}}{escape(bottom)}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


# --- render ---------------------------------------------------------------------------

def render_tightened(
    source: Path,
    out_path: Path,
    segments: list,
    video_info: dict,
    ass_path: Path = None,
    brand_path: Path = None,
    layout: str = "blur",
    focus: float = 0.5,
    zoom: float = 1.0,
    crop_height: int = BANNER_FREE_HEIGHT,
    crop_top: int = 0,
    fill: float = 1.0,
    clean_backdrop: bool = True,
    tracks: list = None,
    music: Path = None,
    music_db: float = -28.0,
    duck: bool = False,
    crf: int = 19,
) -> Path:
    """One ffmpeg pass: seek, trim the kept pieces, concat, reframe, brand, fade."""
    clip_start = segments[0][0]
    clip_end = segments[-1][1]
    span = clip_end - clip_start
    duration = sum(b - a for a, b in segments)
    per_piece_crop = layout == "portrait" and tracks is not None

    # Two-pass loudness: measure the exact tightened speech first so the render lands
    # on -14 LUFS instead of 1-2.5 LU under it.
    measured = measure_speech_loudnorm(source, segments)
    if measured is None:
        print("      could not pre-measure speech loudness; using single-pass loudnorm")
    loudnorm = speech_loudnorm_filter(measured)

    audio_chains, _ = speech_audio_chains(segments, clip_start)
    chains = []
    labels = []
    for index, (a, b) in enumerate(segments):
        rel_a = max(0.0, a - clip_start)
        rel_b = max(rel_a, b - clip_start)
        video_chain = f"[0:v]trim=start={rel_a:.3f}:end={rel_b:.3f},setpts=PTS-STARTPTS"
        audio_chain = audio_chains[index]
        if per_piece_crop:
            crop_w, crop_h, _, y = portrait_window(
                video_info["width"], video_info["height"], 0.5, crop_height, crop_top, fill)
            x_expr = pan_expression(tracks[index], crop_w, video_info["width"])
            fh = fill_height(fill)
            # crop re-evaluates its x/y expressions every frame, so the window pans.
            window = (f"crop={crop_w}:{crop_h}:x='{x_expr}':y={y},"
                      f"scale={OUT_W}:{fh}:flags=lanczos,{SHARPEN}")
            if fh < OUT_H:
                # The band comes from the whole stage above the banner, so it reads as
                # an out-of-focus backdrop rather than a blurred copy of his head.
                chains.append(
                    f"{video_chain},split=2[full{index}][near{index}];"
                    f"[full{index}]crop=iw:{BANNER_FREE_HEIGHT}:0:0,"
                    f"scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=increase,"
                    f"crop={OUT_W}:{OUT_H},gblur=sigma=30,eq=brightness=-0.12[band{index}];"
                    f"[near{index}]{window}[fg{index}];"
                    f"[band{index}][fg{index}]overlay=(W-w)/2:(H-h)/2[v{index}];"
                    f"{audio_chain}"
                )
            else:
                chains.append(f"{video_chain},{window}[v{index}];{audio_chain}")
        else:
            chains.append(f"{video_chain}[v{index}];{audio_chain}")
        labels.append(f"[v{index}][a{index}]")

    graphs = list(chains)
    graphs.append(f"{''.join(labels)}concat=n={len(segments)}:v=1:a=1[vcat][acat]")

    if per_piece_crop:
        parts = ["[vcat]setpts=PTS-STARTPTS", f"fps={FPS}", "setsar=1"]
    else:
        if layout == "portrait":
            reframe = portrait_graph(video_info["width"], video_info["height"], focus,
                                     crop_height, crop_top, "vcat", fill)
            if fill_height(fill) < OUT_H:
                graphs.append(reframe + "[vpre]")
                graphs.append(
                    "[vpre]split=2[bandbg][bandfg];"
                    f"[bandbg]scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=increase,"
                    f"crop={OUT_W}:{OUT_H},gblur=sigma=30,eq=brightness=-0.12[bandbgb];"
                    "[bandbgb][bandfg]overlay=(W-w)/2:(H-h)/2[vfill]")
                reframe = "[vfill]setpts=PTS-STARTPTS"
        elif layout == "blur" and clean_backdrop:
            reframe = clean_blur_graph(video_info["width"], video_info["height"],
                                       focus, zoom, "vcat")
        else:
            reframe = _video_graph(layout, video_info["width"], video_info["height"],
                                   focus, zoom, input_label="vcat")
        parts = [reframe, f"fps={FPS}", "setsar=1"]

    for overlay in (ass_path, brand_path):
        if overlay is not None:
            parts.append(f"ass=filename='{ffmpeg_path_arg(overlay)}'"
                         f":fontsdir='{ffmpeg_path_arg(fonts_dir())}':shaping=complex")
    parts.append("fade=t=in:st=0:d=0.25")
    parts.append(f"fade=t=out:st={max(0.0, duration - 0.3):.2f}:d=0.3")
    graphs.append(",".join(parts) + "[vout]")

    # Both mix inputs are pinned to the same format. Left to amix, a mono bed (the
    # synthesised ones are mono) drags the stereo speech down to mono and the final
    # lands about 1 LU under target.
    mix_format = f"aformat=sample_rates={OUT_AUDIO_RATE}:channel_layouts=stereo"
    if music is not None:
        gain = music_gain(music, music_db)
        graphs.append(f"[acat]{loudnorm},{mix_format}"
                      + (",asplit=2[speech][control]" if duck else "[speech]"))
        graphs.append(
            f"[1:a]atrim=0:{duration:.3f},asetpts=PTS-STARTPTS,{mix_format},"
            f"volume={gain:.1f}dB,"
            f"afade=t=in:st=0:d=1.5,afade=t=out:st={max(0.0, duration - 2.0):.2f}:d=2.0[bed]")
        bed = "bed"
        if duck:
            # The speech is also the control signal, so the bed sits louder in gaps
            # and gets out of the way whenever he speaks.
            graphs.append("[bed][control]sidechaincompress="
                          "threshold=0.03:ratio=6:attack=15:release=350:makeup=1[bedduck]")
            bed = "bedduck"
        graphs.append(f"[speech][{bed}]amix=inputs=2:duration=first:normalize=0,"
                      "afade=t=in:st=0:d=0.2,"
                      f"afade=t=out:st={max(0.0, duration - 0.25):.2f}:d=0.25[aout]")
    else:
        graphs.append(f"[acat]{loudnorm},{mix_format},afade=t=in:st=0:d=0.2,"
                      f"afade=t=out:st={max(0.0, duration - 0.25):.2f}:d=0.25[aout]")

    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
               "-ss", f"{clip_start:.3f}", "-t", f"{span + 1.0:.3f}", "-i", str(source)]
    if music is not None:
        command += ["-stream_loop", "-1", "-i", str(music)]
    command += [
        "-filter_complex", ";".join(graphs),
        "-map", "[vout]", "-map", "[aout]",
        "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-profile:v", "high", "-level", "4.1",
        "-c:a", "aac", "-b:a", "192k", "-ar", str(OUT_AUDIO_RATE),
        "-r", str(FPS), "-avoid_negative_ts", "make_zero",
        "-movflags", "+faststart",
        str(out_path),
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    run(command)
    return out_path


# --- preview --------------------------------------------------------------------------

def preview_frame(source: Path, when: float, out_path: Path, video_info: dict,
                  focus: float, crop_height: int, crop_top: int, fill: float,
                  auto_focus: bool = False, layout: str = "portrait",
                  zoom: float = 1.0) -> Path:
    """Write one still showing exactly how the framing will look.

    Reuses the same geometry as the renderer, so a preview cannot drift from the render.
    """
    width, height = video_info["width"], video_info["height"]

    if layout != "portrait":
        graph = (clean_blur_graph(width, height, focus, zoom, "0:v") if layout == "blur"
                 else _video_graph(layout, width, height, focus, zoom, input_label="0:v"))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{when:.3f}",
             "-i", str(source), "-filter_complex", graph, "-frames:v", "1", "-q:v", "2",
             str(out_path)])
        print(f"  preview at {fmt_ts(when)}: {layout} layout, zoom {zoom:.2f}, "
              f"showing {width / max(1.0, zoom):.0f}px of {width}px width\n    -> {out_path}")
        return out_path

    crop_w, crop_h, _, y = portrait_window(width, height, 0.5, crop_height, crop_top, fill)
    centre = focus
    if auto_focus:
        found, mass = locate_speaker(source, when, crop_w / width)
        if found is not None and mass >= TRACK_MIN_MASS:
            centre = found
    _, _, x, _ = portrait_window(width, height, centre, crop_height, crop_top, fill)
    fh = fill_height(fill)
    window = f"crop={crop_w}:{crop_h}:{x}:{y},scale={OUT_W}:{fh}:flags=lanczos,{SHARPEN}"
    if fh < OUT_H:
        graph = (f"[0:v]split=2[full][near];[full]crop=iw:{BANNER_FREE_HEIGHT}:0:0,"
                 f"scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=increase,"
                 f"crop={OUT_W}:{OUT_H},gblur=sigma=30,eq=brightness=-0.12[band];"
                 f"[near]{window}[fg];[band][fg]overlay=(W-w)/2:(H-h)/2")
    else:
        graph = f"[0:v]{window}"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{when:.3f}",
         "-i", str(source), "-filter_complex", graph, "-frames:v", "1", "-q:v", "2",
         str(out_path)])
    print(f"  preview at {fmt_ts(when)}: window {crop_w}x{crop_h} of {width}x{height}, "
          f"panel {OUT_W}x{fh} ({fh / OUT_H * 100:.0f}% of frame height), centre {centre:.2f}")
    print(f"    banner {'included' if crop_top + crop_h > 900 else 'cropped out'} -> {out_path}")
    return out_path


# --- CLI ------------------------------------------------------------------------------

def parse_ranges(values) -> list:
    out = []
    for item in values or []:
        try:
            a, _, b = item.partition("-")
            out.append((float(a), float(b)))
        except ValueError as exc:
            raise SystemExit(f"ERROR: bad --drop range {item!r}, use START-END") from exc
    return out


def process(folder: Path, args) -> int:
    moments = json.loads((folder / storage.MOMENTS_JSON).read_text(encoding="utf-8"))
    clips = moments.get("clips") or []
    if not clips:
        raise RuntimeError(f"no clips in {folder / storage.MOMENTS_JSON}")

    work = storage.work_dir(folder)
    audio = work / "audio.wav"
    # The source video can live elsewhere than the working folder, which lets the
    # audio and caches sit on a reliable local disk while the large video stays put.
    source = Path(args.source) if args.source else folder / storage.VIDEO_NAME
    if not audio.is_file():
        raise RuntimeError(f"missing master audio: {audio}")
    if not args.measure and not source.is_file():
        raise RuntimeError(f"missing source video: {source}")

    info = probe_video(source) if not args.measure else {"width": 0, "height": 0}
    drop = parse_ranges(args.drop)
    chosen = [args.clip] if args.clip else range(1, len(clips) + 1)
    made = 0

    for index in chosen:
        if not 1 <= index <= len(clips):
            raise SystemExit(f"ERROR: no clip {index}; folder has {len(clips)}")
        clip = clips[index - 1]
        name = f"short_{index:02d}"
        start = float(args.start) if args.start is not None else float(clip["start"])
        end = float(args.end) if args.end is not None else float(clip["end"])
        if end <= start:
            raise SystemExit("ERROR: --end must be greater than --start")
        original = end - start

        pauses = find_pauses(audio, start, end)
        segments = plan_segments(start, end, pauses, drop)
        if not segments:
            print(f"  {name}: no usable audio, skipped")
            continue

        tightened = sum(b - a for a, b in segments)
        removed = original - tightened
        print(f"\n  {name}  {fmt_ts(start)}-{fmt_ts(end)}")
        print(f"    original     : {original:.2f}s")
        print(f"    pauses found : {len(pauses)} ({sum(b - a for a, b in pauses):.2f}s of dead air)")
        if drop:
            print("    dropped      : " + ", ".join(f"{a:.0f}-{b:.0f}s" for a, b in drop))
        print(f"    tightened    : {tightened:.2f}s  (removed {removed:.2f}s, "
              f"{removed / original * 100:.1f}%)")
        print(f"    pieces       : {len(segments)}")
        if args.measure:
            continue
        if removed < MIN_SAVING and not args.force:
            print("    already tight : left as it is, no re-encode")
            continue

        ass_path = None
        # An explicit cache matters when a clip is re-cut longer than the one the
        # original captions were timed for.
        cache = Path(args.captions_cache) if args.captions_cache else work / f"{name}_captions.json"
        if args.captions != "none" and cache.is_file():
            payload = json.loads(cache.read_text(encoding="utf-8"))
            caption_segments = remap_segments(payload.get("segments") or [], segments)
            if caption_segments:
                ass_path = build_ass(
                    caption_segments, 0.0, tightened, work / f"{name}_tight.ass",
                    style=args.captions, font=args.font or DEFAULT_FONT,
                    position=args.caption_pos, top_offset_px=args.caption_top_offset)
                print(f"    captions     : {len(caption_segments)} cards remapped")
        if ass_path is None:
            print(f"    captions     : none "
                  f"({'disabled' if args.captions == 'none' else 'no cached timings'})")

        brand_path = None
        if args.brand_top or args.brand_bottom:
            brand_path = brand_ass(args.brand_top or "", args.brand_bottom or "", tightened,
                                   work / f"{name}_brand.ass", font=args.brand_font)
            print("    branding     : " + " / ".join(
                x for x in (args.brand_top, args.brand_bottom) if x))

        music = Path(args.music) if args.music else None
        if music is not None and not music.is_file():
            raise SystemExit(f"ERROR: music file not found: {music}")
        if music is not None:
            print(f"    music bed    : {music.name}, {abs(args.music_db):.0f} dB under the speech"
                  + (", ducked under the voice" if args.duck else ""))

        tracks = None
        if args.layout == "portrait" and args.auto_focus:
            crop_w, _, _, _ = portrait_window(info["width"], info["height"], 0.5,
                                              args.crop_height, args.crop_top, args.fill)
            tracks = plan_tracks(source, segments, crop_w / info["width"], args.focus)
            centres = [c for piece in tracks for _, c in piece]
            print(f"    tracking     : {len(centres)} samples, "
                  f"{min(centres):.2f}-{max(centres):.2f} across the frame")

        # Writing elsewhere matters when the storage drive is unreliable: the final
        # faststart pass reopens the file, and a drive hiccup there loses the render.
        destination = Path(args.out_dir) if args.out_dir else folder
        destination.mkdir(parents=True, exist_ok=True)
        out_path = destination / (args.out_name or f"{name}_tight.mp4")
        render_tightened(
            source, out_path, segments, info, ass_path=ass_path, brand_path=brand_path,
            layout=args.layout, focus=args.focus, zoom=args.zoom,
            crop_height=args.crop_height, crop_top=args.crop_top, fill=args.fill,
            clean_backdrop=not args.keep_backdrop_banner, tracks=tracks,
            music=music, music_db=args.music_db, duck=args.duck, crf=args.crf,
        )
        size = out_path.stat().st_size / (1024 * 1024)
        print(f"    wrote        : {out_path.name} ({size:.1f} MB, {args.layout} layout)")
        made += 1

    return made


def parse_args():
    p = argparse.ArgumentParser(description="Cut dead air out of a Short and re-render it.")
    p.add_argument("--folder", required=True, help="a sermon folder under the storage root")
    p.add_argument("--source", default=None,
                   help="source video path, when it is not <folder>/video.mp4")
    p.add_argument("--clip", type=int, default=None,
                   help="only this pick from moments.json (1-based); default all")
    p.add_argument("--start", type=float, default=None, help="override clip start (sermon seconds)")
    p.add_argument("--end", type=float, default=None, help="override clip end (sermon seconds)")
    p.add_argument("--drop", action="append",
                   help="cut this START-END range out too, e.g. dead visuals; repeatable")
    p.add_argument("--out-name", default=None, help="output file name")
    p.add_argument("--out-dir", default=None,
                   help="write the render here instead of the sermon folder")
    p.add_argument("--measure", action="store_true",
                   help="report what would be removed, render nothing")
    p.add_argument("--preview-at", type=float, default=None,
                   help="write a single still of the framing at this sermon second and exit")
    p.add_argument("--force", action="store_true",
                   help="re-render even when there is little dead air to remove")
    p.add_argument("--layout", default="blur", choices=["blur", "crop", "portrait"])
    p.add_argument("--focus", type=float, default=0.5,
                   help="horizontal centre, 0=left 1=right; also the tracking fallback")
    p.add_argument("--auto-focus", action="store_true",
                   help="portrait: follow the speaker, panning within each piece")
    p.add_argument("--zoom", type=float, default=1.0, help="blur layout only, 1.0-1.5")
    p.add_argument("--crop-height", type=int, default=BANNER_FREE_HEIGHT,
                   help=f"portrait window height in source pixels (default {BANNER_FREE_HEIGHT})")
    p.add_argument("--crop-top", type=int, default=0, help="portrait window top edge")
    p.add_argument("--fill", type=float, default=1.0,
                   help="portrait: share of frame height the video fills; lower = wider view")
    p.add_argument("--keep-backdrop-banner", action="store_true",
                   help="build the blurred backdrop from the whole frame (repeats the banner)")
    p.add_argument("--brand-top", default=None, help="series label, top right of every frame")
    p.add_argument("--brand-bottom", default=None, help="church or channel credit, bottom")
    p.add_argument("--music", default=None,
                   help="background bed; must be a track you have the rights to use")
    p.add_argument("--music-db", type=float, default=-28.0,
                   help="how far under the speech the bed sits (default -28); measured, "
                        "so it means the same for any file")
    p.add_argument("--duck", action="store_true",
                   help="dip the bed automatically whenever he speaks")
    p.add_argument("--captions", default="highlight", choices=["highlight", "plain", "none"])
    p.add_argument("--captions-cache", default=None,
                   help="caption timings to remap, instead of the clip's default cache")
    p.add_argument("--caption-pos", default="top", choices=["top", "bottom"])
    p.add_argument("--caption-top-offset", type=int, default=0)
    p.add_argument("--font", default=None,
                   help=f"caption font (default {DEFAULT_FONT}; see captions.FONT_PROFILES)")
    p.add_argument("--brand-font", default="Nirmala UI",
                   help="font for the series label and church credit (mixed Telugu/Latin)")
    p.add_argument("--crf", type=int, default=19)
    return p.parse_args()


def main():
    args = parse_args()
    folder = Path(args.folder)
    if not folder.is_dir():
        sys.exit(f"ERROR: not a folder: {folder}")

    if args.preview_at is not None:
        source = Path(args.source) if args.source else folder / storage.VIDEO_NAME
        if not source.is_file():
            sys.exit(f"ERROR: missing source video: {source}")
        out = Path(args.out_name) if args.out_name else folder / f"preview_{int(args.preview_at)}s.jpg"
        preview_frame(source, float(args.preview_at), out, probe_video(source),
                      args.focus, args.crop_height, args.crop_top, args.fill,
                      args.auto_focus, layout=args.layout, zoom=args.zoom)
        return

    print(f"Tightening {folder.name}")
    made = process(folder, args)
    print(f"\nDone. {made} file(s) written.")


if __name__ == "__main__":
    main()

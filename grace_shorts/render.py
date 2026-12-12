"""Render a 1080x1920 Short with one ffmpeg pass: reframe, normalise audio, burn captions."""

from pathlib import Path

from util import ffmpeg_path_arg, run

OUT_W, OUT_H = 1080, 1920
FPS = 30
WINDOWS_FONTS = "C:/Windows/Fonts"
# Fonts shipped with the project (the Telugu caption font). libass still finds system
# fonts such as Nirmala UI through DirectWrite, so pointing fontsdir here loses nothing.
PROJECT_FONTS = Path(__file__).with_name("fonts")


def fonts_dir() -> str:
    return str(PROJECT_FONTS) if PROJECT_FONTS.is_dir() else WINDOWS_FONTS

# Sermon sources come off YouTube at low resolution, so everything gets upscaled.
# A mild unsharp pass counteracts the softness without looking crunchy.
SHARPEN = "unsharp=5:5:0.7:5:5:0.0"


def _video_graph(
    layout: str,
    width: int,
    height: int,
    focus: float,
    zoom: float = 1.0,
    focus_end: float = None,
    pan_seconds: float = 0.0,
    input_label: str = "0:v",
) -> str:
    """Filter graph turning one labelled source frame into a 9:16 canvas."""
    source = f"[{input_label}]setpts=PTS-STARTPTS,"
    if layout == "blur":
        # Whole frame kept near native scale, on a blurred fill. A modest zoom trims
        # empty side space without the severe enlargement of a full 9:16 crop. Focus
        # selects where that trim falls: 0=left, 0.5=centre, 1=right.
        zoom = max(1.0, min(1.5, float(zoom)))
        foreground_w = int(round(OUT_W * zoom))
        foreground_w -= foreground_w % 2
        pan = max(0.0, min(1.0, focus))
        if focus_end is not None and pan_seconds > 0:
            end_pan = max(0.0, min(1.0, focus_end))
            delta = end_pan - pan
            pan_expr = (
                f"({pan:.6f}+{delta:.6f}*min(t/{float(pan_seconds):.3f}\\,1))"
            )
            overlay = f"overlay=x='(W-w)*{pan_expr}':y=(H-h)/2:eval=frame"
        else:
            overlay = f"overlay=(W-w)*{pan:.6f}:(H-h)/2"
        return (
            f"{source}split=2[bg][fg];"
            f"[bg]scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=increase,"
            f"crop={OUT_W}:{OUT_H},gblur=sigma=30,eq=brightness=-0.12[bgb];"
            f"[fg]scale={foreground_w}:-2:flags=lanczos,{SHARPEN}[fgs];"
            f"[bgb][fgs]{overlay}"
        )

    target_w = int(round(height * OUT_W / OUT_H))
    if target_w >= width:
        # Source is already narrower than 9:16 - fit it and pad instead of cropping.
        return (
            f"{source}scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=decrease,"
            f"pad={OUT_W}:{OUT_H}:(ow-iw)/2:(oh-ih)/2:black,{SHARPEN}"
        )

    crop_w = target_w - (target_w % 2)
    x = int((width - crop_w) * max(0.0, min(1.0, focus)))
    x -= x % 2
    return (
        f"{source}crop={crop_w}:{height}:{x}:0,"
        f"scale={OUT_W}:{OUT_H}:flags=lanczos,{SHARPEN}"
    )


def render_short(
    source: Path,
    out_path: Path,
    start: float,
    duration: float,
    video_info: dict,
    ass_path: Path = None,
    layout: str = "crop",
    focus: float = 0.5,
    zoom: float = 1.0,
    focus_end: float = None,
    pan_seconds: float = 0.0,
    crf: int = 19,
) -> Path:
    parts = [
        _video_graph(
            layout, video_info["width"], video_info["height"], focus, zoom,
            focus_end, pan_seconds,
        )
    ]
    parts.append(f"fps={FPS}")
    parts.append("setsar=1")

    if ass_path is not None:
        # The 'ass' filter with shaping=complex, not 'subtitles'. Telugu needs complex
        # text shaping to join consonant clusters (వ్రా, క్ష, ప్ర) into single conjunct
        # glyphs. The 'subtitles' filter only does simple shaping, which renders each
        # consonant separately with visible viramas.
        parts.append(
            f"ass=filename='{ffmpeg_path_arg(ass_path)}'"
            f":fontsdir='{ffmpeg_path_arg(fonts_dir())}'"
            f":shaping=complex"
        )

    fade_out = max(0.0, duration - 0.3)
    parts.append("fade=t=in:st=0:d=0.25")
    parts.append(f"fade=t=out:st={fade_out:.2f}:d=0.3")

    video_graph = ",".join(parts) + "[vout]"
    audio_graph = (
        "[0:a]asetpts=PTS-STARTPTS,loudnorm=I=-14:TP=-1.5:LRA=11,"
        "afade=t=in:st=0:d=0.2,"
        f"afade=t=out:st={max(0.0, duration - 0.25):.2f}:d=0.25[aout]"
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{start:.3f}",
        "-t", f"{duration:.3f}",
        "-i", str(source),
        "-filter_complex", f"{video_graph};{audio_graph}",
        "-map", "[vout]", "-map", "[aout]",
        "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-profile:v", "high", "-level", "4.1",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-r", str(FPS),
        "-avoid_negative_ts", "make_zero",
        "-movflags", "+faststart",
        str(out_path),
    ])
    return out_path

"""Diagnose why the two-pass loudnorm still lands under -14 LUFS on tightened clips.

Rebuilds clip 2's kept pieces exactly as tighten.py does, then measures the audio at
each stage: raw concat, single-pass loudnorm, two-pass loudnorm, two-pass + bed mix.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "grace_shorts"))
import tighten  # noqa: E402

STAGE = Path(r"c:\Users\USER\OneDrive\Documents\desktop\youtube_shorts\_staging"
             r"\2zAvzE27_qE_sovereign_god_vinakamumdee")
SOURCE = Path(r"G:\sridhar-shorts\2zAvzE27_qE_sovereign_god_vinakamumdee\video.mp4")
CLIP = int(sys.argv[1]) if len(sys.argv) > 1 else 2


def ebur(graph_tail, extra_inputs=()):
    segs = SEGMENTS
    clip_start = segs[0][0]
    span = segs[-1][1] - clip_start
    chains, concat = tighten.speech_audio_chains(segs, clip_start)
    graph = ";".join(chains + [concat, graph_tail])
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-vn",
           "-ss", f"{clip_start:.3f}", "-t", f"{span + 1.0:.3f}", "-i", str(SOURCE)]
    for extra in extra_inputs:
        cmd += ["-stream_loop", "-1", "-i", str(extra)]
    cmd += ["-filter_complex", graph, "-map", "[m]", "-f", "null", "-"]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                          errors="replace")
    text = proc.stderr + proc.stdout
    i = re.findall(r"I:\s*(-?[0-9.]+)\s*LUFS", text)
    lra = re.findall(r"LRA:\s*([0-9.]+)\s*LU", text)
    pk = re.findall(r"Peak:\s*(-?[0-9.]+)\s*dBFS", text)
    if not i:
        return "FAILED: " + text[-600:]
    return f"I={i[-1]} LUFS  LRA={lra[-1] if lra else '?'}  peak={pk[-1] if pk else '?'}"


moments = json.loads((STAGE / "moments.json").read_text(encoding="utf-8"))["clips"]
clip = moments[CLIP - 1]
# Reproduce tighten's segment plan from the master WAV.
wav = STAGE / "_work" / "audio.wav"
pauses = tighten.find_pauses(wav, clip["start"], clip["end"])
SEGMENTS = tighten.plan_segments(clip["start"], clip["end"], pauses)

print(f"clip {CLIP}: {len(SEGMENTS)} pieces, {sum(b - a for a, b in SEGMENTS):.2f}s kept")
measured = tighten.measure_speech_loudnorm(SOURCE, SEGMENTS)
print("measured:", measured)
two = tighten.speech_loudnorm_filter(measured)

print("raw concat         :", ebur("[acat]ebur128=framelog=quiet:peak=true[m]"))
print("single-pass        :", ebur("[acat]loudnorm=I=-14:TP=-1.5:LRA=11,"
                                   "ebur128=framelog=quiet:peak=true[m]"))
print("two-pass           :", ebur(f"[acat]{two},ebur128=framelog=quiet:peak=true[m]"))
print("two-pass dual_mono :", ebur(f"[acat]{two}:dual_mono=true,"
                                   "ebur128=framelog=quiet:peak=true[m]"))
print("two-pass + limiter :", ebur(
    f"[acat]{two},alimiter=limit=0.89:attack=3:release=40:level=false,"
    "ebur128=framelog=quiet:peak=true[m]"))
print("gain+limiter       :", ebur(
    f"[acat]volume={(-14 - measured['input_i']):.2f}dB,"
    "alimiter=limit=0.84:attack=4:release=60:level=false,"
    "ebur128=framelog=quiet:peak=true[m]"))
print("comp+gain+limiter  :", ebur(
    "[acat]acompressor=threshold=-24dB:ratio=3:attack=6:release=120:knee=6:makeup=0dB,"
    f"volume={(-14 - measured['input_i'] + 5):.2f}dB,"
    "alimiter=limit=0.84:attack=4:release=60:level=false,"
    "ebur128=framelog=quiet:peak=true[m]"))

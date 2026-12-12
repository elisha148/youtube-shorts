"""Compose an original worship-style music bed for sermon Shorts.

Everything here is synthesised from scratch - no samples, no borrowed melody - so there
is no licence to worry about and no copyright claim on upload. The style is deliberately
hymn-like: a slow four-chord progression, a sustained organ-ish pad, gentle piano-like
plucks on the chord tones, and a soft bass. No drums, so the many splice joins in a
tightened Short stay inaudible under it.

Usage:
  python compose_bed.py --out bed.wav --seconds 150 --key D --mood worship
"""

import argparse
import math
import struct
import wave
from pathlib import Path

RATE = 44100

# Progressions in scale degrees; each entry is (root_degree, quality).
# Hymn-like movement that resolves home: I - V - vi - IV and the like.
PROGRESSIONS = {
    # Warm, confident, "He reigns" - good for sovereignty / assurance.
    "worship": [(1, "maj"), (5, "maj"), (6, "min"), (4, "maj")],
    # Gentle and reflective - for prayer, grace, comfort.
    "reflective": [(1, "maj"), (4, "maj"), (6, "min"), (5, "maj")],
    # Solemn, weightier - for judgement, repentance, the cross.
    "solemn": [(6, "min"), (4, "maj"), (1, "maj"), (5, "maj")],
    # Rising - promise, assurance, "He will do it". Lands on the IV so it feels open.
    "hopeful": [(1, "maj"), (3, "min"), (6, "min"), (4, "maj")],
    # Soft - comfort for the hurting. Stays close to home, moves little.
    "tender": [(1, "maj"), (6, "min"), (4, "maj"), (1, "maj")],
}

KEYS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11,
        "Db": 1, "Eb": 3, "Gb": 6, "Ab": 8, "Bb": 10}

MAJOR_SCALE = [0, 2, 4, 5, 7, 9, 11]


def note_hz(semitone_from_c4: float) -> float:
    return 261.6256 * (2.0 ** (semitone_from_c4 / 12.0))


def chord_semitones(key_offset: int, degree: int, quality: str) -> list:
    root = key_offset + MAJOR_SCALE[(degree - 1) % 7]
    third = 4 if quality == "maj" else 3
    return [root, root + third, root + 7]


def env_pad(t: float, length: float) -> float:
    """Slow swell in and out across a whole chord, so changes blur together."""
    attack, release = 1.2, 1.6
    if t < attack:
        return t / attack
    if t > length - release:
        return max(0.0, (length - t) / release)
    return 1.0


def env_pluck(t: float) -> float:
    """Piano-like: quick attack, exponential decay."""
    if t < 0:
        return 0.0
    return math.exp(-t * 1.8) * min(1.0, t / 0.008)


def pad_wave(freq: float, t: float) -> float:
    """Organ-ish: fundamental plus soft octave and fifth, slight detune for warmth."""
    return (math.sin(2 * math.pi * freq * t)
            + 0.45 * math.sin(2 * math.pi * freq * 2.003 * t)
            + 0.25 * math.sin(2 * math.pi * freq * 1.5 * t)
            + 0.18 * math.sin(2 * math.pi * freq * 0.5 * t)) / 1.9


def pluck_wave(freq: float, t: float) -> float:
    """Piano-like: fundamental with decaying upper partials."""
    return (math.sin(2 * math.pi * freq * t)
            + 0.5 * math.sin(2 * math.pi * freq * 2 * t) * math.exp(-t * 3)
            + 0.25 * math.sin(2 * math.pi * freq * 3 * t) * math.exp(-t * 5)) / 1.6


def compose(seconds: float, key: str, mood: str, bpm: float) -> list:
    key_offset = KEYS[key]
    progression = PROGRESSIONS[mood]
    beat = 60.0 / bpm
    bar = beat * 4                 # one chord per bar
    total = int(seconds * RATE)
    out = [0.0] * total

    # Pluck pattern inside each bar, in beats: a gentle arpeggio, not a rhythm.
    pluck_times = [0.0, 1.0, 2.0, 2.5, 3.0]

    bar_index = 0
    bar_start = 0.0
    while bar_start < seconds:
        degree, quality = progression[bar_index % len(progression)]
        tones = chord_semitones(key_offset, degree, quality)
        # Pad sits an octave down for warmth; plucks sit in the middle register.
        pad_freqs = [note_hz(s - 12) for s in tones]
        pluck_freqs = [note_hz(s) for s in tones] + [note_hz(tones[0] + 12)]
        bass_freq = note_hz(tones[0] - 24)

        first = int(bar_start * RATE)
        last = min(total, int((bar_start + bar) * RATE))
        for i in range(first, last):
            t = i / RATE
            local = t - bar_start
            pad = sum(pad_wave(f, t) for f in pad_freqs) / len(pad_freqs)
            bass = math.sin(2 * math.pi * bass_freq * t) * 0.6
            sample = (pad * 0.55 + bass * 0.25) * env_pad(local, bar)
            out[i] += sample

        # Plucks: each one an independent decaying note.
        for k, pt in enumerate(pluck_times):
            freq = pluck_freqs[k % len(pluck_freqs)]
            onset = bar_start + pt * beat
            start_i = int(onset * RATE)
            end_i = min(total, int((onset + 2.5) * RATE))
            for i in range(start_i, end_i):
                t = i / RATE
                rel = t - onset
                out[i] += pluck_wave(freq, rel) * env_pluck(rel) * 0.22

        bar_start += bar
        bar_index += 1

    # Whole-track fade in/out and a gentle soft-clip so peaks never crack.
    fade = int(2.0 * RATE)
    for i in range(min(fade, total)):
        g = i / fade
        out[i] *= g
        out[total - 1 - i] *= g
    peak = max(abs(v) for v in out) or 1.0
    norm = 0.7 / peak
    return [math.tanh(v * norm * 1.2) * 0.85 for v in out]


def write_wav(samples: list, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = b"".join(struct.pack("<h", int(max(-1.0, min(1.0, s)) * 32767)) for s in samples)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes(frames)


def main():
    p = argparse.ArgumentParser(description="Compose an original worship-style bed.")
    p.add_argument("--out", required=True)
    p.add_argument("--seconds", type=float, default=150.0)
    p.add_argument("--key", default="D", choices=sorted(KEYS))
    p.add_argument("--mood", default="worship", choices=sorted(PROGRESSIONS))
    p.add_argument("--bpm", type=float, default=66.0,
                   help="slow hymn tempo; one chord per bar")
    args = p.parse_args()
    samples = compose(args.seconds, args.key, args.mood, args.bpm)
    write_wav(samples, Path(args.out))
    print(f"wrote {args.out}: {args.seconds:.0f}s, key {args.key}, {args.mood}, {args.bpm:.0f} bpm")


if __name__ == "__main__":
    main()

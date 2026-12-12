"""Pick the moments in a sermon worth cutting into Shorts.

The sermon is analysed in overlapping 15-minute windows so the whole message is covered.
Candidates are snapped to transcript sentence boundaries; durations vary 22-58s and are
never forced to 30s.
"""

import json
import math

from llm import parse_json_array
from util import fmt_ts, parse_ts

WINDOW_SECONDS = 15 * 60
# Windows overlap so a moment straddling a boundary is seen whole by one of them.
WINDOW_STEP = WINDOW_SECONDS - 75

MIN_SECONDS = 22.0
MAX_SECONDS = 58.0

PICK_PROMPT = """You are choosing moments from a Telugu Christian sermon to publish as
YouTube Shorts for the congregation and seekers. Below is a timestamped transcript window.

Pick up to {want} moments that would stand completely on their own as a 22-58 second
vertical video. Each must begin and end on a sentence boundary from the transcript.

PREFER:
- A Bible verse quoted and then applied to the listener's life.
- Statements about who God is or what Christ has done.
- Direct address to the viewer ("నీవు", "మీరు"), a challenge or a comfort.
- An illustration that fully resolves inside the clip.

REJECT:
- Greetings, announcements, offerings, birthday wishes, housekeeping.
- Requests for someone to read aloud ("చదవండి", "చదవమ్మా", "చదువు").
- Singing, prayer openings, anything needing the previous ten minutes to make sense.
- Moments that end mid-thought or on a question the clip never answers.

For each pick return ONLY JSON in this array form:
[{{"start":"HH:MM:SS","end":"HH:MM:SS","score":1-10,
   "title_te":"short Telugu title, max 60 chars",
   "hook_te":"the exact opening sentence from the transcript",
   "description_te":"2-3 Telugu sentences for the video description",
   "engagement_question_te":"one Telugu question inviting comments",
   "verse":"Bible reference if one is quoted, else empty",
   "hashtags":["#tag1","#tag2"],
   "reason":"one English sentence on why this moment works",
   "title_en":"English title"}}]

TRANSCRIPT WINDOW ({label}):
{text}
"""


class MomentFinder:
    def __init__(self, picker):
        self.picker = picker

    def find(self, segments: list, want: int) -> list:
        candidates = []
        windows = list(_windows(segments))
        for index, (win_start, win_end, win_segments) in enumerate(windows, 1):
            label = f"{fmt_ts(win_start)}-{fmt_ts(win_end)}"
            prompt = PICK_PROMPT.format(
                want=max(2, want), label=label, text=_timed_text(win_segments))
            try:
                raw = self.picker.generate(prompt, json_out=True, temperature=0.3,
                                           max_output_tokens=8192)
                found = parse_json_array(raw)
            except Exception as exc:
                print(f"  window {index}/{len(windows)} {label}: FAILED "
                      f"({str(exc)[:70]})")
                continue
            kept = []
            for item in found:
                clip = _normalise(item, win_start, win_end)
                if clip:
                    kept.append(snap_to_speech(clip, segments))
            best = max((c["score"] for c in kept), default=0)
            print(f"  window {index}/{len(windows)} {label}: {len(kept)} candidate(s), "
                  f"best score {best:.0f}")
            candidates.extend(kept)
        return _rank_and_dedupe(candidates, segments, want)


def _windows(segments: list):
    if not segments:
        return
    total = float(segments[-1]["end"])
    start = 0.0
    while True:
        end = min(total, start + WINDOW_SECONDS)
        part = [s for s in segments if s["end"] > start and s["start"] < end]
        if part:
            yield start, end, part
        if end >= total:
            break
        start += WINDOW_STEP


def _timed_text(segments: list) -> str:
    return "\n".join(f"[{fmt_ts(s['start'])} - {fmt_ts(s['end'])}] {s['text']}"
                     for s in segments)


def normalise_engagement_question(value) -> str:
    text = str(value or "").strip()
    if not text:
        return "ఈ సందేశం మీకు ఎలా అనిపించింది?"
    if not text.endswith("?"):
        text = text.rstrip(".!") + "?"
    return text


def _normalise(item, win_start: float, win_end: float):
    if not isinstance(item, dict):
        return None
    try:
        start = parse_ts(item.get("start"))
        end = parse_ts(item.get("end"))
        score = float(item.get("score") or 0)
    except (ValueError, TypeError):
        return None
    if end <= start:
        return None
    # Allow a little slack past the window edge for a sentence that runs over.
    if start < win_start - 5 or end > win_end + 20:
        return None
    duration = end - start
    if duration < MIN_SECONDS - 4 or duration > MAX_SECONDS + 12:
        return None
    hashtags = [str(t).strip() for t in (item.get("hashtags") or []) if str(t).strip()]
    hashtags = [t if t.startswith("#") else f"#{t}" for t in hashtags][:4]
    return {
        "start": round(start, 2),
        "end": round(end, 2),
        "duration": round(duration, 2),
        "score": max(0.0, min(10.0, score)),
        "title_te": str(item.get("title_te") or "").strip()[:60],
        "title_en": str(item.get("title_en") or "").strip()[:80],
        "hook_te": str(item.get("hook_te") or "").strip(),
        "description_te": str(item.get("description_te") or "").strip(),
        "engagement_question_te": normalise_engagement_question(
            item.get("engagement_question_te")),
        "verse": str(item.get("verse") or "").strip(),
        "hashtags": hashtags,
        "reason": str(item.get("reason") or "").strip(),
    }


def snap_to_speech(clip: dict, segments: list) -> dict:
    """Move the cut to the nearest transcript sentence boundaries.

    Picks come back as HH:MM:SS, which rounds to the second; snapping to the segment the
    model was quoting keeps the cut from clipping a word, and the small lead-in gives
    the first syllable room to land.
    """
    start, end = clip["start"], clip["end"]
    starts = [s["start"] for s in segments]
    ends = [s["end"] for s in segments]
    if starts:
        start = min(starts, key=lambda t: abs(t - start))
    if ends:
        end = min(ends, key=lambda t: abs(t - end))
    if end - start < MIN_SECONDS:
        later = [t for t in ends if t - start >= MIN_SECONDS]
        if later:
            end = min(later)
    if end - start > MAX_SECONDS:
        earlier = [t for t in ends if MIN_SECONDS <= t - start <= MAX_SECONDS]
        if earlier:
            end = max(earlier)
    start = max(0.0, start - 0.15)
    end = end + 0.35
    out = dict(clip)
    out["start"] = round(start, 2)
    out["end"] = round(end, 2)
    out["duration"] = round(end - start, 2)
    return out


def _rank_and_dedupe(candidates: list, segments: list, want: int) -> list:
    ranked = sorted(candidates, key=lambda c: (-c["score"], c["start"]))
    chosen = _dedupe(ranked, want)
    # Present in sermon order so short_01 is the earliest moment.
    return sorted(chosen, key=lambda c: c["start"])


def _dedupe(clips: list, want: int) -> list:
    """Keep the best-scoring clip from any group that overlaps in time."""
    chosen = []
    for clip in clips:
        overlaps = any(
            clip["start"] < other["end"] + 20 and clip["end"] > other["start"] - 20
            for other in chosen
        )
        if overlaps:
            continue
        chosen.append(clip)
        if len(chosen) >= want:
            break
    return chosen

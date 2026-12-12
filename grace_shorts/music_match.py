"""Choose a music bed that fits what the preacher is actually saying.

One bed for every Short is wrong: a clip about God's tender comfort and a clip about
judgement should not share the same chords. This reads the clip's own transcript, asks
Gemini for a musical plan (mood, key, tempo, intensity) and hands it to compose_bed.py,
which synthesises the bed from scratch. So the fit comes from the text, and the audio is
still original - nothing sampled, nothing a copyright claim can attach to.

The plan is cached beside the clip's caption cache. A re-render re-uses it and spends
nothing. Any Gemini failure falls back to the house default rather than blocking a render.
"""

import json
import subprocess
import sys
from pathlib import Path

from llm import parse_json_array

MOODS = ("worship", "reflective", "solemn", "hopeful", "tender")
KEYS = ("C", "D", "E", "F", "G", "A", "Bb", "Eb", "Ab")

PROMPT = """You are scoring background music for a 20-90 second Telugu Christian sermon clip.
The music is an instrumental pad under the preacher's voice, hymn-like, no drums.
Read what he says and choose the musical shape that fits it.

Choose from exactly these values:
- mood: worship (confident, God reigns), reflective (gentle, grace, prayer),
        solemn (weighty: judgement, sin, the cross), hopeful (rising, promise, assurance),
        tender (soft, comfort, God's love for the hurting)
- key: one of C, D, E, F, G, A, Bb, Eb, Ab   (major keys brighter; Eb/Ab/F warmer; E/A darker)
- bpm: 54-76 (slower = more solemn or tender)
- intensity: 0.4-1.0 (how present the bed may be; lower under emotional, quiet speech)

Return ONLY a JSON array with one object:
[{{"mood":"...","key":"...","bpm":66,"intensity":0.7,"reason":"one English sentence"}}]

CLIP TRANSCRIPT:
{text}
"""

DEFAULT_PLAN = {"mood": "worship", "key": "D", "bpm": 66, "intensity": 0.7,
                "reason": "house default"}


def _normalise(item) -> dict:
    plan = dict(DEFAULT_PLAN)
    if not isinstance(item, dict):
        return plan
    mood = str(item.get("mood") or "").strip().lower()
    key = str(item.get("key") or "").strip()
    if mood in MOODS:
        plan["mood"] = mood
    if key in KEYS:
        plan["key"] = key
    try:
        plan["bpm"] = int(max(54, min(76, float(item.get("bpm") or 66))))
    except (TypeError, ValueError):
        pass
    try:
        plan["intensity"] = round(max(0.4, min(1.0, float(item.get("intensity") or 0.7))), 2)
    except (TypeError, ValueError):
        pass
    plan["reason"] = str(item.get("reason") or "").strip()[:200]
    return plan


def plan_for(text: str, picker, cache_path: Path = None) -> dict:
    """Ask the model for a musical plan for this clip; cached, with a safe fallback."""
    if cache_path and cache_path.is_file():
        try:
            return _normalise(json.loads(cache_path.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError):
            pass
    try:
        raw = picker.generate(PROMPT.format(text=text[:6000]), json_out=True,
                              temperature=0.2, max_output_tokens=400)
        items = parse_json_array(raw)
        plan = _normalise(items[0] if items else None)
    except Exception as exc:
        print(f"      music plan failed ({str(exc)[:60]}); using house default")
        plan = dict(DEFAULT_PLAN)
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    return plan


def compose(plan: dict, seconds: float, out_path: Path) -> Path:
    """Render the plan with compose_bed.py. Bed is a little longer than the clip so the
    tail fade never lands inside the speech."""
    if out_path.is_file():
        return out_path
    length = max(30.0, seconds + 8.0)
    subprocess.run([
        sys.executable, str(Path(__file__).with_name("compose_bed.py")),
        "--out", str(out_path), "--seconds", f"{length:.0f}",
        "--key", plan["key"], "--mood", plan["mood"], "--bpm", str(plan["bpm"]),
    ], check=True, capture_output=True)
    return out_path


def bed_db(plan: dict, base_db: float = -24.0) -> float:
    """Translate intensity into how far under the speech the bed sits.

    intensity 1.0 -> base level; 0.4 -> about 7 dB quieter. Quiet, emotional speech gets
    a quieter bed so his voice is never crowded.
    """
    return round(base_db - (1.0 - plan["intensity"]) * 12.0, 1)

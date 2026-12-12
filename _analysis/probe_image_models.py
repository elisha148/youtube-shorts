"""Can any configured project generate an image on the free tier right now?

Tries the flash-lite image model first (cheapest quota), then flash, on every key.
Stops at the first success. Prints the exact quota metric when refused.
"""
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "grace_shorts"))
import grace_shorts as core  # noqa: E402

core.load_env()
keys = core.gemini_key()
from google import genai  # noqa: E402
from google.genai import types  # noqa: E402

OUT = Path(__file__).with_name("mock") / "probe_image.png"
PROMPT = ("Cinematic vertical photograph, 9:16. A single old wooden cross on a hill at dawn, "
          "soft golden light breaking through clouds, mist in the valley, no people, no text, "
          "no lettering, muted warm palette, shallow depth of field, film grain.")
MODELS = ["gemini-3.1-flash-lite-image", "gemini-3.1-flash-image", "gemini-2.5-flash-image"]

for index, key in enumerate(keys, 1):
    client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=120000))
    for model in MODELS:
        t0 = time.time()
        try:
            resp = client.models.generate_content(
                model=model, contents=PROMPT,
                config=types.GenerateContentConfig(
                    response_modalities=["IMAGE"],
                    image_config=types.ImageConfig(aspect_ratio="9:16"),
                    automatic_function_calling={"disable": True},
                ))
            for part in resp.candidates[0].content.parts:
                if getattr(part, "inline_data", None) and part.inline_data.data:
                    OUT.write_bytes(part.inline_data.data)
                    print(f"project {index} {model}: image saved "
                          f"({len(part.inline_data.data)} bytes, {time.time() - t0:.1f}s)")
                    usage = getattr(resp, "usage_metadata", None)
                    if usage:
                        print("  tokens:", usage)
                    sys.exit(0)
            print(f"project {index} {model}: no image in reply")
        except Exception as exc:
            text = str(exc)
            metric = re.search(r"Quota exceeded for metric: ([\w./]+)", text)
            limit = re.search(r"limit: (\d+)", text)
            print(f"project {index} {model}: {text[:28]} "
                  f"{metric.group(1) if metric else ''} {('limit ' + limit.group(1)) if limit else ''}")
print("no project could generate an image on the free tier")

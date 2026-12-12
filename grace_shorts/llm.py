"""Model clients: Gemini for transcription and picking, Bedrock (Claude) for picking.

Gemini's free tier allows only 20 requests per day per model per project, so the client
rotates through projects and then through fallback models when one is capped. Bedrock
clients are built on a credential-blinded session so the bearer token is the only thing
that can authenticate; this machine also holds ambient credentials for a client account
that must never be used.
"""

import json
import os
import re
import time

GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.6-flash")
BEDROCK_MODEL = os.environ.get("BEDROCK_MODEL", "us.anthropic.claude-sonnet-4-6")
BEDROCK_REGION = os.environ.get("BEDROCK_REGION", "us-east-1")

MIN_CALL_GAP = 4.0
# Long batch runs hit per-minute free-tier limits repeatedly. Waiting several minutes
# is far cheaper than abandoning a sermon, and per-chunk caching means nothing is lost
# if we do eventually give up.
MAX_RETRIES = 7
MAX_BACKOFF = 300.0
RETRYABLE = ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "500", "INTERNAL",
             "DEADLINE", "Throttling", "ServiceUnavailable", "ModelTimeout",
             "timeout", "Timeout", "TimeoutError", "ReadError", "RemoteProtocolError")
# google-genai has no default request timeout, so a stalled response hangs a run
# forever (observed: 80+ minutes idle on one 300 s chunk). A 300 s audio chunk
# normally transcribes in 40-60 s, so 4 minutes is generous headroom.
GEMINI_TIMEOUT_MS = int(os.environ.get("GEMINI_TIMEOUT_MS", "240000"))


def gemini_api_keys(explicit=None) -> list[str]:
    """Resolve Gemini credentials without exposing or persisting their values.

    An explicit CLI key remains exclusive for backwards compatibility. Otherwise a
    comma-separated ``GEMINI_API_KEYS`` list takes precedence over the legacy singular
    ``GEMINI_API_KEY``. Empty and duplicate entries are removed in stable order.
    """
    if explicit:
        raw_values = [explicit] if isinstance(explicit, str) else list(explicit)
    else:
        multi = os.environ.get("GEMINI_API_KEYS", "")
        raw_values = multi.split(",") if multi.strip() else [os.environ.get("GEMINI_API_KEY", "")]
    keys = []
    seen = set()
    for value in raw_values:
        key = str(value or "").strip()
        if key and key not in seen:
            keys.append(key)
            seen.add(key)
    return keys


def parse_json_array(raw: str) -> list:
    """Pull a JSON array out of a model reply, tolerating fences and stray prose."""
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"```\s*$", "", text).strip()
    if not text:
        return []
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\[.*\]", text, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
            except json.JSONDecodeError:
                return _salvage_objects(text)
        else:
            # Hitting the output token cap truncates the array mid-object. Keep the
            # objects that did come through rather than losing the whole window.
            return _salvage_objects(text)
    if isinstance(data, dict):
        for key in ("segments", "clips", "moments", "results", "items", "data"):
            if isinstance(data.get(key), list):
                return data[key]
        return []
    return data if isinstance(data, list) else []


def _salvage_objects(text: str) -> list:
    """Recover every complete {...} object from a truncated or malformed JSON array."""
    out = []
    depth = 0
    start = None
    in_string = False
    escaped = False

    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}":
            if depth:
                depth -= 1
                if depth == 0 and start is not None:
                    try:
                        out.append(json.loads(text[start:index + 1]))
                    except json.JSONDecodeError:
                        pass
                    start = None

    if out:
        print(f"      recovered {len(out)} item(s) from a truncated reply")
    return out


class _Retrying:
    """Shared spacing + backoff so free-tier limits do not kill a long run."""

    def __init__(self):
        self._last = 0.0

    def _call(self, fn, describe: str):
        wait = 10.0
        for attempt in range(1, MAX_RETRIES + 1):
            gap = time.monotonic() - self._last
            if gap < MIN_CALL_GAP:
                time.sleep(MIN_CALL_GAP - gap)
            try:
                result = fn()
                self._last = time.monotonic()
                return result
            except Exception as exc:
                self._last = time.monotonic()
                # httpx timeout errors often stringify to "", so include the class name.
                message = f"{type(exc).__name__}: {exc}"
                # A daily cap will not clear by waiting, so surface it at once and let
                # the caller switch models instead of sleeping through the backoff.
                if _is_daily_cap(message):
                    raise
                if attempt == MAX_RETRIES or not any(k in message for k in RETRYABLE):
                    raise
                delay = wait
                hinted = re.search(r"retryDelay['\"]?:\s*['\"]?(\d+)s", message)
                if hinted:
                    delay = max(delay, float(hinted.group(1)) + 1)
                print(f"      {describe}: rate limited, retrying in {delay:.0f}s "
                      f"({attempt}/{MAX_RETRIES - 1})")
                time.sleep(delay)
                wait = min(wait * 2, MAX_BACKOFF)
        return None


# The free tier allows only 20 requests per day *per model*, so when one model is
# exhausted we move to the next instead of giving up. gemini-2.0-flash and
# gemini-2.5-flash are retired and return 404, so they are not listed.
FALLBACK_MODELS = [
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3-flash-preview",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-flash-latest",
    "gemini-flash-lite-latest",
]

DAILY_CAP_MARKERS = ("PerDay", "RequestsPerDay", "free_tier_requests")


def _is_daily_cap(message: str) -> bool:
    return "429" in message and any(m in message for m in DAILY_CAP_MARKERS)


class Gemini(_Retrying):
    """Text/audio calls with per-model and per-project daily-quota rotation."""

    name = "gemini"

    def __init__(self, api_key, model: str = None, client_factory=None):
        super().__init__()
        keys = gemini_api_keys(api_key)
        if not keys:
            raise RuntimeError("no Gemini API key configured")
        if client_factory is None:
            from google import genai
            from google.genai import types

            http_options = types.HttpOptions(timeout=GEMINI_TIMEOUT_MS)

            def client_factory(api_key):
                return genai.Client(api_key=api_key, http_options=http_options)

        first = model or GEMINI_MODEL
        self._models = [first] + [m for m in FALLBACK_MODELS if m != first]
        self._clients = [client_factory(api_key=key) for key in keys]
        self._model_index = 0
        self._key_index = 0
        self._client = self._clients[0]

    @property
    def model(self) -> str:
        return self._models[self._model_index]

    @property
    def project_number(self) -> int:
        """One-based project position for diagnostics; never reveals a credential."""
        return self._key_index + 1

    @property
    def project_count(self) -> int:
        return len(self._clients)

    def _next_pair(self) -> bool:
        """Move to the next project/model pair after a recognized daily cap."""
        exhausted_model = self.model
        exhausted_project = self.project_number
        if self._key_index + 1 < len(self._clients):
            self._key_index += 1
            self._client = self._clients[self._key_index]
            print(
                f"      {exhausted_model} hit its daily cap on project "
                f"{exhausted_project}/{self.project_count}; switching to project "
                f"{self.project_number}/{self.project_count}")
            return True
        if self._model_index + 1 >= len(self._models):
            return False
        self._model_index += 1
        self._key_index = 0
        self._client = self._clients[0]
        print(
            f"      {exhausted_model} exhausted across {self.project_count} project(s); "
            f"switching to {self.model} on project 1/{self.project_count}")
        return True

    def _run_rotating(self, make_call, describe: str) -> str:
        """Try each model/project quota pair; ordinary rate limits still back off."""
        while True:
            try:
                return self._call(make_call, describe)
            except Exception as exc:
                if _is_daily_cap(str(exc)) and self._next_pair():
                    continue
                raise

    def generate(self, prompt: str, json_out: bool = True, temperature: float = 0.3,
                 max_output_tokens: int = None) -> str:
        config = {
            "temperature": temperature,
            "automatic_function_calling": {"disable": True},
        }
        if json_out:
            config["response_mime_type"] = "application/json"
        if max_output_tokens is not None:
            config["max_output_tokens"] = int(max_output_tokens)

        def run():
            resp = self._client.models.generate_content(
                model=self.model, contents=prompt, config=config)
            return resp.text or ""

        return self._run_rotating(run, "gemini")

    def generate_with_audio(self, prompt: str, audio_path, temperature: float = 0.0) -> str:
        """Upload and generate on one project; re-upload after project rotation."""
        config = {
            "temperature": temperature,
            "response_mime_type": "application/json",
            "automatic_function_calling": {"disable": True},
        }
        while True:
            # Uploaded file resources are project-scoped. Capture this client so both
            # generation and cleanup use the project that owns the upload.
            client = self._client
            uploaded = None
            try:
                uploaded = self._call(
                    lambda: client.files.upload(file=str(audio_path)),
                    "gemini-audio-upload")
                deadline = time.monotonic() + 180
                while uploaded.state.name == "PROCESSING" and time.monotonic() < deadline:
                    time.sleep(2)
                    uploaded = client.files.get(name=uploaded.name)
                if uploaded.state.name == "FAILED":
                    raise RuntimeError("Gemini could not process the audio chunk")

                def run():
                    resp = client.models.generate_content(
                        model=self.model, contents=[prompt, uploaded], config=config)
                    return resp.text or ""

                return self._call(run, "gemini-audio")
            except Exception as exc:
                if _is_daily_cap(str(exc)) and self._next_pair():
                    continue
                raise
            finally:
                if uploaded is not None:
                    try:
                        client.files.delete(name=uploaded.name)
                    except Exception:
                        pass


def _bearer_only_session():
    """A botocore session that cannot see any ambient AWS credentials.

    This machine has AWS credentials configured for a different (client) account.
    The Bedrock API key is a bearer token for its own account, and bearer auth needs
    no SigV4 credentials at all - so we blind the session to profiles and credential
    files. If the bearer token were ever missing, calls fail loudly instead of
    quietly billing somebody else's account.
    """
    import botocore.session

    session = botocore.session.Session()
    session.set_config_variable("credentials_file", os.devnull)
    session.set_config_variable("config_file", os.devnull)
    session.set_config_variable("profile", None)
    resolver = session.get_component("credential_provider")
    for name in ("env", "assume-role", "sso", "shared-credentials-file",
                 "custom-process", "config-file", "iam-role", "container-role"):
        try:
            resolver.remove(name)
        except Exception:
            pass
    return session


class Bedrock(_Retrying):
    """Claude on Bedrock for moment selection. Text only - Bedrock has no speech-to-text."""

    name = "bedrock"

    def __init__(self, model: str = None, region: str = None):
        super().__init__()
        import boto3
        from botocore.config import Config

        if not os.environ.get("AWS_BEARER_TOKEN_BEDROCK"):
            raise RuntimeError(
                "AWS_BEARER_TOKEN_BEDROCK is not set. Put your Bedrock API key in .env."
            )
        self.model = model or BEDROCK_MODEL
        # bedrock-runtime must remain the only AWS client the pipeline creates.
        self._client = boto3.Session(
            botocore_session=_bearer_only_session()
        ).client(
            "bedrock-runtime",
            region_name=region or BEDROCK_REGION,
            config=Config(retries={"max_attempts": 3, "mode": "standard"},
                          read_timeout=180),
        )

    def generate(self, prompt: str, json_out: bool = True, temperature: float = 0.3,
                 max_output_tokens: int = 8192) -> str:
        # Telugu output is token-heavy, so always set maxTokens explicitly with
        # headroom, and let parse_json_array salvage a truncated array.
        def run():
            resp = self._client.converse(
                modelId=self.model,
                messages=[{"role": "user", "content": [{"text": prompt}]}],
                inferenceConfig={"maxTokens": int(max_output_tokens),
                                 "temperature": temperature},
            )
            parts = resp.get("output", {}).get("message", {}).get("content", [])
            return "".join(p.get("text", "") for p in parts)

        return self._call(run, "bedrock")

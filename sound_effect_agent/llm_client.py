from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from threading import Lock


DEFAULT_BASE_URL = "https://gpt-i18n.byteintl.net/gpt/openapi/online/multimodal/crawl"
DEFAULT_API_VERSION = "2024-03-01-preview"
DEFAULT_GPT_MODEL = "gpt-5.4-mini-2026-03-17"
DEFAULT_GEMINI_MODEL = "gemini-2.5-pro"
DEFAULT_GEMINI_MODELS = ["gemini-2.5-pro", "gemini-2.5-pro-preview-05-06"]
DEFAULT_GPT_MODELS = ["gpt-5.4-mini-2026-03-17"]
_REQUEST_LOCK = Lock()
_LAST_REQUEST_AT = 0.0
_KEY_LOCK = Lock()
_KEY_INDEX = 0


def load_env(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def parse_json_array(text: str) -> list[dict]:
    body = extract_json_body(text, "[", "]")
    data = loads_model_json(body)
    if not isinstance(data, list):
        raise ValueError("Model JSON output must be an array.")
    return data


def parse_json_object(text: str) -> dict:
    body = extract_json_body(text, "{", "}")
    data = loads_model_json(body)
    if not isinstance(data, dict):
        raise ValueError("Model JSON output must be an object.")
    return data


def extract_json_body(text: str, start_char: str, end_char: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`")
        if stripped.lower().startswith("json"):
            stripped = stripped[4:].strip()
    start = stripped.find(start_char)
    end = stripped.rfind(end_char)
    if start < 0 or end < start:
        raise ValueError(f"Model output did not contain JSON:\n{text}")
    return stripped[start : end + 1]


def loads_model_json(body: str):
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        repaired = repair_model_json(body)
        return json.loads(repaired)


def repair_model_json(body: str) -> str:
    repaired = re.sub(r",\s*([}\]])", r"\1", body)
    repaired = re.sub(r"}\s*{", "},{", repaired)
    repaired = re.sub(r"]\s*{", "],{", repaired)
    repaired = re.sub(r'(?<=[0-9"\]}])\s*\n\s*(?="[^"\n]+"\s*:)', ",\n", repaired)
    return repaired


class AzureChatClient:
    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        api_version: str | None = None,
        timeout: int | None = None,
    ) -> None:
        keys = collect_api_keys(api_key)
        if not keys:
            raise RuntimeError("Set GEMINI_API_KEY, GPT5_API_KEY, OPENAI_API_KEY, or *_API_KEYS.")
        self.model_candidates = collect_model_candidates(model)
        self.model = self.model_candidates[0]
        self._preferred_model: str | None = None
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.api_version = api_version or os.environ.get("LLM_API_VERSION") or DEFAULT_API_VERSION
        self.api_keys = keys
        self.timeout = timeout or int(os.environ.get("SFX_LLM_TIMEOUT", "900"))
        self.clients = [self._build_client(key) for key in self.api_keys]

    def create(self, content: list[dict]) -> str:
        completion = self._create_with_retry(content)
        if hasattr(completion, "model_dump_json"):
            data = json.loads(completion.model_dump_json())
        else:
            data = completion
        return data["choices"][0]["message"]["content"]

    def _create_with_retry(self, content: list[dict]):
        max_retries = int(os.environ.get("SFX_LLM_MAX_RETRIES", "3"))
        base_sleep = float(os.environ.get("SFX_LLM_RETRY_SLEEP", "10"))
        last_exc: Exception | None = None
        for attempt in range(max_retries + 1):
            for model in self._ordered_models():
                for _ in self.clients:
                    try:
                        throttle_llm_request()
                        completion = self._next_client().chat.completions.create(
                            model=model,
                            messages=[{"role": "user", "content": content}],
                        )
                        self.model = model
                        self._preferred_model = model
                        return completion
                    except Exception as exc:
                        last_exc = exc
            if attempt >= max_retries:
                raise last_exc or RuntimeError("Model request failed.")
            time.sleep(base_sleep * (2 ** attempt))

    def _ordered_models(self) -> list[str]:
        if self._preferred_model and self._preferred_model in self.model_candidates:
            return [self._preferred_model] + [model for model in self.model_candidates if model != self._preferred_model]
        return self.model_candidates

    def _next_client(self):
        global _KEY_INDEX
        with _KEY_LOCK:
            client = self.clients[_KEY_INDEX % len(self.clients)]
            _KEY_INDEX += 1
        return client

    def _build_client(self, api_key: str):
        try:
            import openai
        except ImportError as exc:
            raise RuntimeError("Install openai first: python3 -m pip install openai") from exc

        headers = {}
        log_id = os.environ.get("X_TT_LOGID") or os.environ.get("X-TT-LOGID")
        if log_id:
            headers["X-TT-LOGID"] = log_id
        kwargs = {
            "azure_endpoint": self.base_url,
            "api_version": self.api_version,
            "api_key": api_key,
            "timeout": self.timeout,
        }
        if headers:
            kwargs["default_headers"] = headers
        return openai.AzureOpenAI(**kwargs)


def collect_api_keys(api_key: str | None = None) -> list[str]:
    raw_values = []
    if api_key:
        raw_values.append(api_key)
    raw_values.extend(
        value
        for value in [
            os.environ.get("GEMINI_API_KEYS"),
            os.environ.get("GPT5_API_KEYS"),
            os.environ.get("OPENAI_API_KEYS"),
            os.environ.get("GEMINI_API_KEY"),
            os.environ.get("GPT5_API_KEY"),
            os.environ.get("OPENAI_API_KEY"),
        ]
        if value
    )
    keys = []
    seen = set()
    for raw in raw_values:
        for key in re.split(r"[,;\n]+", raw):
            key = key.strip().strip('"').strip("'")
            if key and key not in seen:
                keys.append(key)
                seen.add(key)
    return keys


def collect_model_candidates(model: str | None = None) -> list[str]:
    raw_values = []
    if model:
        raw_values.append(model)
    model_text = str(model or "").lower()
    env_names = ["OPENAI_MODELS", "LLM_MODELS"]
    if "gemini" in model_text:
        env_names = ["GEMINI_MODELS"] + env_names
    elif "gpt" in model_text:
        env_names = ["GPT5_MODELS"] + env_names
    else:
        env_names = ["GEMINI_MODELS", "GPT5_MODELS"] + env_names
    raw_values.extend(value for value in [os.environ.get(name) for name in env_names] if value)
    candidates = []
    seen = set()
    for raw in raw_values:
        for item in re.split(r"[,;\n]+", raw):
            item = item.strip().strip('"').strip("'")
            if item and item not in seen:
                candidates.append(item)
                seen.add(item)
    if not candidates:
        candidates = [DEFAULT_GEMINI_MODEL]
    lower = " ".join(candidates).lower()
    defaults = DEFAULT_GEMINI_MODELS if "gemini" in lower else DEFAULT_GPT_MODELS if "gpt" in lower else []
    for item in defaults:
        if item not in seen:
            candidates.append(item)
            seen.add(item)
    return candidates


def is_rate_limit_error(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None)
    if status_code == 429:
        return True
    text = str(exc).lower()
    return "429" in text or "qpm" in text or ("rate" in text and "limit" in text)


def is_retryable_error(exc: Exception) -> bool:
    if is_rate_limit_error(exc):
        return True
    text = str(exc).lower()
    status_code = getattr(exc, "status_code", None)
    if status_code in {408, 409, 425, 500, 502, 503, 504}:
        return True
    return "timeout" in text or "timed out" in text or "forward to backend error" in text


def throttle_llm_request() -> None:
    global _LAST_REQUEST_AT
    min_interval = float(os.environ.get("SFX_LLM_MIN_INTERVAL", "0"))
    if min_interval <= 0:
        return
    with _REQUEST_LOCK:
        now = time.monotonic()
        wait = min_interval - (now - _LAST_REQUEST_AT)
        if wait > 0:
            time.sleep(wait)
        _LAST_REQUEST_AT = time.monotonic()

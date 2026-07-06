from __future__ import annotations

import json
import os


class ChatCompletionsClient:
    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str,
        api_version: str,
        chat_completions_url: str | None = None,
        endpoint_style: str = "azure",
    ):
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.api_version = api_version
        self.chat_completions_url = chat_completions_url
        self.endpoint_style = endpoint_style
        self.client = self._build_client()

    def create(self, content: list[dict], timeout: int = 300) -> str:
        completion = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": content}],
        )
        if hasattr(completion, "model_dump_json"):
            data = json.loads(completion.model_dump_json())
        else:
            data = completion
        return data["choices"][0]["message"]["content"]

    def _build_client(self):
        try:
            import openai
        except ImportError as exc:
            raise RuntimeError("Install openai first: python3 -m pip install openai") from exc

        headers = self._extra_headers()
        kwargs = {
            "azure_endpoint": self.base_url,
            "api_version": self.api_version,
            "api_key": self.api_key,
        }
        if headers:
            kwargs["default_headers"] = headers
        return openai.AzureOpenAI(**kwargs)

    def _extra_headers(self) -> dict[str, str]:
        headers = {}
        log_id = os.environ.get("X_TT_LOGID") or os.environ.get("X-TT-LOGID")
        if log_id:
            headers["X-TT-LOGID"] = log_id
        extra = os.environ.get("LLM_EXTRA_HEADERS")
        if extra:
            headers.update(json.loads(extra))
        return headers


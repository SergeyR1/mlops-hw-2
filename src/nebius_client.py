"""LLM client boundary.

Nebius remains the default provider for the homework submission.
When YANDEX_API_KEY and YANDEX_FOLDER_ID are set, use Yandex AI Studio
as a local fallback while keeping the rest of the app unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from openai import OpenAI

from src.config import get_settings

import json
import re

@dataclass
class _Message:
    content: str


@dataclass
class _Choice:
    message: _Message


@dataclass
class _Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class _Completion:
    choices: list[_Choice]
    usage: _Usage | None = None


def _coerce_json(text: str) -> str:
    """Pull the first JSON object out of a possibly chatty Yandex reply."""
    text = text.strip()
    # strip ```json ... ``` fences if present
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        return fenced.group(1)
    brace = re.search(r"\{.*\}", text, re.DOTALL)
    if brace:
        candidate = brace.group(0)
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            pass
    return text


def _extract_response_text(response: Any) -> str:
    output_text = getattr(response, "output_text", None)
    if output_text:
        return output_text

    chunks: list[str] = []
    for item in getattr(response, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            text = getattr(content, "text", None)
            if text:
                chunks.append(text)
    return "\n".join(chunks)


def _extract_usage(response: Any) -> _Usage:
    usage = getattr(response, "usage", None)
    if usage is None:
        return _Usage()

    input_tokens = getattr(usage, "input_tokens", 0) or 0
    output_tokens = getattr(usage, "output_tokens", 0) or 0
    return _Usage(prompt_tokens=input_tokens, completion_tokens=output_tokens)


class _YandexChatCompletions:
    def __init__(self, client, folder_id, default_model, judge_model, judge_source_name):
        self._client = client
        self._folder_id = folder_id
        self._default_model = default_model
        self._judge_model = judge_model
        self._judge_source_name = judge_source_name

    def create(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        response_format: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> _Completion:
        system_parts = [
            m["content"] for m in messages if m.get("role") == "system"
        ]
        user_parts = [
            m["content"] for m in messages if m.get("role") != "system"
        ]

        instructions = "\n\n".join(system_parts).strip()
        user_input = "\n\n".join(user_parts).strip()

        json_schema_hint = None
        if response_format is not None:
            schema = (
                response_format.get("json_schema", {})
                .get("schema", {})
            )
            props = schema.get("properties", {})
            enum_lines = []
            for field, spec in props.items():
                if "enum" in spec:
                    allowed = ", ".join(spec["enum"])
                    enum_lines.append(f'- "{field}" must be one of: {allowed}')
            json_schema_hint = (
                "\n\nReply with ONLY a single compact JSON object, no Markdown, "
                "no comments, no extra text. The object must match this schema:\n"
                + "\n".join(enum_lines)
                + '\nExample: {"verdict": "answered_correctly"}'
            )
            instructions = (instructions + json_schema_hint).strip()

        yandex_model = self._resolve_model(model)

        response = self._client.responses.create(
            model=yandex_model,
            input=user_input,
            instructions=instructions or None,
            temperature=temperature,
            max_output_tokens=kwargs.get("max_output_tokens", 1500),
        )

        text = _extract_response_text(response)
        if response_format is not None:
            text = _coerce_json(text)
        return _Completion(
            choices=[_Choice(message=_Message(content=text))],
            usage=_extract_usage(response),
        )

    def _resolve_model(self, model: str) -> str:
        if model.startswith("gpt://"):
            return model
        # The judge passes settings.judge_model; route it to the stronger model.
        if model == self._judge_source_name:
            return f"gpt://{self._folder_id}/{self._judge_model}"
        return f"gpt://{self._folder_id}/{self._default_model}"


class _YandexChat:
    def __init__(self, client, folder_id, default_model, judge_model, judge_source_name):
        self.completions = _YandexChatCompletions(
            client=client,
            folder_id=folder_id,
            default_model=default_model,
            judge_model=judge_model,
            judge_source_name=judge_source_name,
        )


class _YandexClient:
    def __init__(self, client, folder_id, default_model, judge_model, judge_source_name):
        self.chat = _YandexChat(
            client=client,
            folder_id=folder_id,
            default_model=default_model,
            judge_model=judge_model,
            judge_source_name=judge_source_name,
        )


@lru_cache(maxsize=1)
def get_client() -> OpenAI | _YandexClient:
    settings = get_settings()

    if settings.yandex_api_key and settings.yandex_folder_id:
        yandex_client = OpenAI(
            api_key=settings.yandex_api_key.get_secret_value(),
            base_url=settings.yandex_base_url,
            project=settings.yandex_folder_id,
        )
        return _YandexClient(
            client=yandex_client,
            folder_id=settings.yandex_folder_id,
            default_model=settings.yandex_model,
            judge_model=settings.yandex_judge_model,
            judge_source_name=settings.judge_model,
        )

    if settings.nebius_api_key is None:
        raise RuntimeError(
            "No LLM provider configured. Set either NEBIUS_API_KEY "
            "or both YANDEX_API_KEY and YANDEX_FOLDER_ID."
        )

    return OpenAI(
        api_key=settings.nebius_api_key.get_secret_value(),
        base_url=settings.nebius_base_url,
    )
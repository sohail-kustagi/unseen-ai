"""Dual-tier structured LLM router: Colab vLLM Multi-LoRA primary + local Ollama fallback."""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from typing import Literal, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from app.config import get_settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)
LLMRole = Literal["interviewer", "grader", "coach"]

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)


def _extract_json_string(raw_content: str) -> str:
    text = raw_content.strip()
    fence = _CODE_FENCE_RE.search(text)
    if fence:
        text = fence.group(1).strip()
    # Trim any stray prose before first '{' or after last '}'
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


class InferenceRouter:
    def __init__(self) -> None:
        self.last_backend_used: str = "uninitialized"

    async def _call_chat_completions(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        messages: list[dict[str, str]],
        schema_model: type[BaseModel],
        temperature: float,
        timeout_seconds: int,
        max_tokens: int = 900,
        include_thinking_disable: bool = False,
    ) -> httpx.Response:
        url = base_url.rstrip("/") + "/chat/completions"
        payload: dict = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_model.__name__,
                    "strict": True,
                    "schema": schema_model.model_json_schema(),
                },
            },
        }
        if include_thinking_disable:
            # vLLM Qwen3 supports disabling thinking tokens for low-latency structured JSON
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        async with httpx.AsyncClient(timeout=timeout_seconds) as client:
            return await client.post(url, json=payload, headers=headers)

    async def _generate_with_target(
        self,
        *,
        label: str,
        base_url: str,
        api_key: str,
        model: str,
        fallback_model_on_404: str | None,
        system_prompt: str,
        user_prompt: str,
        schema_model: type[T],
        temperature: float,
        timeout_seconds: int,
        max_tokens: int = 900,
        include_thinking_disable: bool,
    ) -> T:
        messages = [
            {"role": "system", "content": system_prompt + "\n\nRespond with ONLY a valid JSON object matching the requested schema."},
            {"role": "user", "content": user_prompt},
        ]

        active_model = model
        resp = await self._call_chat_completions(
            base_url=base_url,
            api_key=api_key,
            model=active_model,
            messages=messages,
            schema_model=schema_model,
            temperature=temperature,
            timeout_seconds=timeout_seconds,
            max_tokens=max_tokens,
            include_thinking_disable=include_thinking_disable,
        )

        # If Colab vLLM is running base Qwen3 before LoRAs are mounted, retry with base model name
        if resp.status_code == 404 and fallback_model_on_404 and fallback_model_on_404 != active_model:
            logger.info("Model '%s' not mounted on %s; retrying with base model '%s'", active_model, label, fallback_model_on_404)
            active_model = fallback_model_on_404
            resp = await self._call_chat_completions(
                base_url=base_url,
                api_key=api_key,
                model=active_model,
                messages=messages,
                schema_model=schema_model,
                temperature=temperature,
                timeout_seconds=timeout_seconds,
                max_tokens=max_tokens,
                include_thinking_disable=include_thinking_disable,
            )

        resp.raise_for_status()
        body = resp.json()
        raw_content = body["choices"][0]["message"]["content"]
        cleaned_json = _extract_json_string(raw_content)

        try:
            parsed = schema_model.model_validate_json(cleaned_json)
            self.last_backend_used = f"{label}:{active_model}"
            return parsed
        except ValidationError as exc:
            logger.warning("Schema validation failed on %s (%s); performing 1 repair retry.", label, exc)
            repair_messages = [
                *messages,
                {"role": "assistant", "content": raw_content},
                {
                    "role": "user",
                    "content": (
                        f"Your previous JSON failed schema validation:\n{exc}\n"
                        "Fix every field constraint and return ONLY the corrected JSON object."
                    ),
                },
            ]
            retry_resp = await self._call_chat_completions(
                base_url=base_url,
                api_key=api_key,
                model=active_model,
                messages=repair_messages,
                schema_model=schema_model,
                temperature=0.0,
                timeout_seconds=timeout_seconds,
                include_thinking_disable=include_thinking_disable,
            )
            retry_resp.raise_for_status()
            retry_content = retry_resp.json()["choices"][0]["message"]["content"]
            parsed = schema_model.model_validate_json(_extract_json_string(retry_content))
            self.last_backend_used = f"{label}:{active_model}"
            return parsed

    async def generate_structured(
        self,
        *,
        role: LLMRole,
        system_prompt: str,
        user_prompt: str,
        schema_model: type[T],
        temperature: float = 0.2,
    ) -> T:
        settings = get_settings()
        inf = settings.inference

        max_tokens = 384 if role == "interviewer" else 1024
        # Tier 1: Colab vLLM Multi-LoRA Bridge (when configured)
        if inf.primary_base_url.strip():
            role_model = getattr(inf.models, role)
            try:
                return await self._generate_with_target(
                    label="colab-vllm",
                    base_url=inf.primary_base_url,
                    api_key=inf.primary_api_key,
                    model=role_model,
                    fallback_model_on_404=inf.models.base,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    schema_model=schema_model,
                    temperature=temperature,
                    timeout_seconds=inf.timeout_seconds,
                    max_tokens=max_tokens,
                    include_thinking_disable=True,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Primary Colab vLLM unavailable (%s); failing over to local Ollama.", exc)

        # Tier 2: Local Ollama Failover (qwen2.5:7b)
        return await self._generate_with_target(
            label="local-ollama",
            base_url=inf.fallback_base_url,
            api_key=inf.fallback_api_key,
            model=inf.fallback_model,
            fallback_model_on_404=None,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema_model=schema_model,
            temperature=temperature,
            timeout_seconds=inf.timeout_seconds,
            max_tokens=max_tokens,
            include_thinking_disable=False,
        )


@lru_cache(maxsize=1)
def get_inference_router() -> InferenceRouter:
    return InferenceRouter()

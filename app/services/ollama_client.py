import os
import re
import time
from typing import Optional

import httpx


class OllamaClient:
    """
    Talks to a locally-running Ollama server (https://ollama.com), NOT
    OpenRouter. No API key is needed — Ollama just needs to be running on
    this machine (or wherever OLLAMA_BASE_URL points) with the required
    models pulled:

        ollama pull qwen2.5:7b
        ollama pull qwen2.5vl:7b   # only needed if vision_model is used

    Configurable via env vars (all optional):
        OLLAMA_BASE_URL   default: http://localhost:11434
        OLLAMA_TEXT_MODEL default: qwen2.5:7b
        OLLAMA_VISION_MODEL default: qwen2.5vl:7b
    """

    def __init__(self):
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        self.url = f"{self.base_url}/api/chat"

        # NOTE: since Kiri OCR now does OCR (see ocr_service.py), nothing in
        # this codebase currently calls Ollama with images, so vision_model
        # is unused today — kept here in case a future service needs it.
        self.vision_model = os.getenv("OLLAMA_VISION_MODEL", "qwen2.5vl:7b")
        self.text_model = os.getenv("OLLAMA_TEXT_MODEL", "qwen2.5:7b")

    async def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        images: Optional[list[str]] = None,
        model: Optional[str] = None,
        temperature: float = 0,
        top_p: float = 0.1,
        max_tokens: int = 700,
        response_format: Optional[dict] = None,  # OpenAI-style {"type": "json_schema", "json_schema": {...}}
        **kwargs,  # Gracefully swallow unused kwargs (e.g. old provider_sort)
    ) -> str:
        messages = []

        # 1. Add system prompt if provided
        if system:
            messages.append({"role": "system", "content": system})

        # 2. Add user prompt. Ollama's native API puts images as raw base64
        #    strings on the message itself (no data: URI, no content-array
        #    wrapping like OpenAI/OpenRouter).
        user_message = {"role": "user", "content": prompt}
        if images:
            user_message["images"] = images
        messages.append(user_message)

        payload = {
            "model": model or self.text_model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "top_p": top_p,
                "num_predict": max_tokens,
            },
        }

        # Ollama's structured-output `format` field wants a bare JSON
        # schema (or the literal string "json"), not the OpenAI
        # {"type": "json_schema", "json_schema": {...}} envelope. Unwrap it
        # so existing callers (voice_service, assistant_service) keep
        # getting enforced JSON output.
        if response_format:
            schema = response_format.get("json_schema", {}).get("schema")
            payload["format"] = schema if schema else "json"

        t0 = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=300.0) as client:
                response = await client.post(self.url, json=payload)
                elapsed = time.perf_counter() - t0

                if response.status_code != 200:
                    print("OLLAMA ERROR RESPONSE:", response.text)
                response.raise_for_status()
                data = response.json()
        except httpx.ConnectError as e:
            raise RuntimeError(
                f"Could not reach Ollama at {self.base_url}. "
                f"Is it running? Start it with `ollama serve` "
                f"(or `ollama run {payload['model']}`)."
            ) from e

        content = data["message"]["content"]

        print(
            f"[Ollama] model={payload['model']} elapsed={elapsed:.2f}s "
            f"done_reason={data.get('done_reason', 'unknown')}"
        )

        if data.get("done_reason") == "length":
            print(
                f"WARNING: Ollama response was truncated (done_reason=length). "
                f"Consider raising max_tokens (currently {max_tokens})."
            )

        return content

    @staticmethod
    def clean_json(raw: str) -> str:
        raw = raw.strip()
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            raw = match.group(0)
        return raw.strip()
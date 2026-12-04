"""LLM provider abstraction: Groq, Gemini, or offline (no model; agents use deterministic fallbacks)."""

import json
import re
import time
from dataclasses import dataclass

import httpx

from app.config import get_settings


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: int = 0


class LLMUnavailable(RuntimeError):
    pass


def provider() -> str:
    s = get_settings()
    p = s.llm_provider.lower()
    if p == "groq" and s.groq_api_key:
        return "groq"
    if p == "gemini" and s.gemini_api_key:
        return "gemini"
    return "offline"


def model_name() -> str | None:
    s = get_settings()
    return {"groq": s.groq_model, "gemini": s.gemini_model}.get(provider())


def verifier_model_name() -> str | None:
    """The verifier runs on a different model than the synthesizer, so it is not grading its own writing."""
    s = get_settings()
    if provider() == "groq":
        return s.groq_verifier_model or s.groq_model
    return model_name()


def available() -> bool:
    return provider() != "offline"


def complete(system: str, user: str, *, json_mode: bool = False, temperature: float = 0.1, max_tokens: int = 1500,
             model: str | None = None) -> LLMResult:
    p = provider()
    if p == "offline":
        raise LLMUnavailable("No LLM configured (LLM_PROVIDER=offline or missing API key)")
    t0 = time.perf_counter()
    if p == "groq":
        res = _groq(system, user, json_mode, temperature, max_tokens, model or get_settings().groq_model)
    else:
        res = _gemini(system, user, json_mode, temperature, max_tokens)
    res.latency_ms = int((time.perf_counter() - t0) * 1000)
    return res


def complete_json(system: str, user: str, **kw) -> tuple[dict, LLMResult]:
    res = complete(system, user, json_mode=True, **kw)
    return parse_json(res.text), res


def parse_json(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            return json.loads(m.group(0))
        raise


def _groq(system, user, json_mode, temperature, max_tokens, model) -> LLMResult:
    from groq import APIConnectionError, APITimeoutError, Groq, RateLimitError

    s = get_settings()
    client = Groq(api_key=s.groq_api_key, max_retries=0)
    kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
    if model.startswith("openai/gpt-oss"):
        kwargs["reasoning_effort"] = "low"  # reasoning tokens count against the 8k tokens/minute free-tier limit
    for attempt in range(8):
        try:
            r = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs,
            )
            return LLMResult(r.choices[0].message.content or "", r.usage.prompt_tokens, r.usage.completion_tokens)
        except RateLimitError as e:  # free tier: 8k tokens/minute; wait as long as Groq asks
            if attempt == 7 or "per day" in str(e).lower():
                raise
            wait = e.response.headers.get("retry-after") if e.response is not None else None
            time.sleep(min(float(wait) + 1, 65) if wait else 6 * (attempt + 1))
        except (APIConnectionError, APITimeoutError):  # flaky network: back off and try again
            if attempt >= 3:
                raise
            time.sleep(5 * (attempt + 1))


def _gemini(system, user, json_mode, temperature, max_tokens) -> LLMResult:
    s = get_settings()
    body = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
    }
    if json_mode:
        body["generationConfig"]["responseMimeType"] = "application/json"
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{s.gemini_model}:generateContent"
    r = httpx.post(url, params={"key": s.gemini_api_key}, json=body, timeout=90)
    r.raise_for_status()
    data = r.json()
    text = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
    usage = data.get("usageMetadata", {})
    return LLMResult(text, usage.get("promptTokenCount", 0), usage.get("candidatesTokenCount", 0))

import json
import logging
from typing import Optional, Type, TypeVar
from pydantic import BaseModel

from src.config import settings

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


def _is_real_key(val: str) -> bool:
    v = (val or "").strip()
    return bool(v and len(v) > 10 and "your_" not in v.lower() and "here" not in v.lower())


def has_llm_configured() -> bool:
    """Returns True if a real OpenAI or Gemini API key is configured."""
    return _is_real_key(settings.OPENAI_API_KEY) or _is_real_key(settings.GEMINI_API_KEY)


def generate_structured(
    system_prompt: str,
    user_prompt: str,
    response_model: Type[T],
) -> Optional[T]:
    """
    Calls OpenAI or Google Gemini to produce a Pydantic-validated structured output.
    Returns None if no API key is set or if the provider call fails.
    """
    if _is_real_key(settings.OPENAI_API_KEY):
        try:
            from openai import OpenAI
            client = OpenAI(api_key=settings.OPENAI_API_KEY.strip())
            resp = client.beta.chat.completions.parse(
                model=settings.OPENAI_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format=response_model,
                temperature=0.0,
            )
            return resp.choices[0].message.parsed
        except Exception as e:
            logger.warning(f"OpenAI structured call failed: {e}")

    if _is_real_key(settings.GEMINI_API_KEY):
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=settings.GEMINI_API_KEY.strip())
        candidates = []
        for m in [settings.GEMINI_MODEL, "gemini-3.5-flash-lite", "gemini-3.5-flash"]:
            if m and m not in candidates:
                candidates.append(m)

        for model_name in candidates:
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=f"{system_prompt}\n\n{user_prompt}",
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=response_model,
                        temperature=0.0,
                    ),
                )
                if resp.text:
                    return response_model.model_validate_json(resp.text)
            except Exception as e:
                logger.warning(f"Gemini structured call failed on {model_name}: {e}")

    return None

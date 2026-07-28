"""
LLM provider abstraction (OpenAI or Anthropic, chosen via LLM_PROVIDER).
All prompt construction lives in the calling services (qa_service,
compare_service, summarize_service); this module only knows how to send a
system+user prompt and return text, so swapping providers/models never
touches business logic.
"""
from functools import lru_cache

from app.core.config import get_settings
from app.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


class LLMClient:
    def __init__(self):
        self.provider = settings.LLM_PROVIDER

    def complete(self, system_prompt: str, user_prompt: str, max_tokens: int = 1000) -> str:
        if self.provider == "openai":
            return self._complete_openai(system_prompt, user_prompt, max_tokens)
        return self._complete_anthropic(system_prompt, user_prompt, max_tokens)

    def _complete_openai(self, system_prompt: str, user_prompt: str, max_tokens: int) -> str:
        from openai import OpenAI
        client = OpenAI(api_key=settings.OPENAI_API_KEY)
        resp = client.chat.completions.create(
            model=settings.OPENAI_CHAT_MODEL,
            max_tokens=max_tokens,
            temperature=0.2,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return resp.choices[0].message.content or ""

    def _complete_anthropic(self, system_prompt: str, user_prompt: str, max_tokens: int) -> str:
        import anthropic
        client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)
        resp = client.messages.create(
            model=settings.ANTHROPIC_MODEL,
            max_tokens=max_tokens,
            temperature=0.2,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        return "".join(block.text for block in resp.content if block.type == "text")


@lru_cache
def get_llm_client() -> LLMClient:
    return LLMClient()

"""The only place that creates or calls LLMs, through LangChain."""

import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import anthropic
from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, ValidationError

from askduck.config import PROJECT_ROOT
from askduck.llm.budget import Budget
from askduck.llm.cache import ResponseCache

MAX_OUTPUT_TOKENS = 4000


@dataclass(frozen=True)
class ModelConfig:
    provider: str
    model: str
    params: dict = field(default_factory=dict)
    # USD per million tokens. Zero means free, and skips the budget check.
    input_price: float = 0.0
    output_price: float = 0.0
    # The prices hold up to this prompt size; longer prompts are refused.
    max_input_tokens: int = 100_000

    @property
    def is_paid(self) -> bool:
        return self.input_price > 0 or self.output_price > 0

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input_price + output_tokens * self.output_price) / 1e6


MODELS = {
    "haiku": ModelConfig(
        provider="anthropic",
        model="claude-haiku-5-5",
        params={"max_tokens": MAX_OUTPUT_TOKENS, "effort": "low"},
        input_price=0.10,
        output_price=0.50,
    ),
    "local": ModelConfig(
        provider="ollama",
        model="qwen2.5-coder:7b",
        # num_ctx: Ollama silently cuts off prompts longer than its context window.
        params={
            "temperature": 0,
            "seed": 0,
            "num_ctx": 16_384,
            "num_predict": MAX_OUTPUT_TOKENS,
        },
        max_input_tokens=12_000,
    ),
}


class LLMUnavailable(Exception):
    """The model could not be called, so this says nothing about how good its answers are."""


@dataclass
class LLMResult:
    parsed: BaseModel | None  # None when the reply was unusable; see error
    error: str | None
    input_tokens: int
    output_tokens: int
    cost_usd: float  # what the response cost originally, even when it came from the cache
    latency_s: float
    cached: bool


def create_chat_model(config: ModelConfig) -> BaseChatModel:
    if config.provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        load_dotenv(PROJECT_ROOT / ".env")
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise LLMUnavailable("No Claude API key found. Put it in .env (see .env.example).")
        return ChatAnthropic(model=config.model, **config.params)
    if config.provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=config.model, **config.params)
    raise ValueError(f"Unknown provider: {config.provider}")


class LLM:
    def __init__(
        self,
        name: str,
        cache: ResponseCache | None = None,
        budget: Budget | None = None,
        factory: Callable[[ModelConfig], BaseChatModel] = create_chat_model,
    ):
        self.name = name
        self.config = MODELS[name]
        self.cache = cache or ResponseCache()
        self.budget = budget or Budget()
        self._factory = factory
        self._chat: BaseChatModel | None = None

    def ask(self, system: str, user: str, schema: type[BaseModel]) -> LLMResult:
        """Send one prompt and return the reply, parsed as an instance of ``schema``."""
        json_schema = schema.model_json_schema()
        key = ResponseCache.key(
            provider=self.config.provider,
            model=self.config.model,
            params=self.config.params,
            system=system,
            user=user,
            schema=json_schema,
        )
        response = self.cache.get(key)
        cached = response is not None
        if response is None:
            response = self._call(system, user, schema, str(json_schema))
            self.cache.put(key, response)

        parsed = response["parsed"]
        return LLMResult(
            parsed=schema.model_validate(parsed) if parsed is not None else None,
            error=response["error"],
            input_tokens=response["input_tokens"],
            output_tokens=response["output_tokens"],
            cost_usd=response["cost_usd"],
            latency_s=response["latency_s"],
            cached=cached,
        )

    def _call(self, system: str, user: str, schema: type[BaseModel], schema_text: str) -> dict:
        # Deliberately high: real text is closer to 3-4 characters per token.
        max_input = (len(system) + len(user) + len(schema_text)) // 2 + 1000
        if max_input > self.config.max_input_tokens:
            raise LLMUnavailable(
                f"The prompt is too long for '{self.name}' (up to {max_input} tokens)."
            )

        if self._chat is None:
            try:
                self._chat = self._factory(self.config)
            except ValidationError as e:
                raise LLMUnavailable(f"Could not set up '{self.name}': {e}") from e
        model = self._chat.with_structured_output(schema, method="json_schema", include_raw=True)

        call_id = None
        if self.config.is_paid:
            worst_case = self.config.cost(max_input, MAX_OUTPUT_TOKENS)
            call_id = self.budget.reserve(worst_case, self.config.model)

        start = time.perf_counter()
        try:
            output = model.invoke([("system", system), ("human", user)])
        except Exception as e:
            # An error status means no answer was produced or billed. After a timeout we
            # can't know, so the reservation stays counted.
            if call_id and isinstance(e, anthropic.APIStatusError):
                self.budget.settle(call_id, 0.0, error=type(e).__name__)
            raise LLMUnavailable(self._explain(e)) from e
        latency = time.perf_counter() - start

        raw, parsed = output["raw"], output["parsed"]
        usage = raw.usage_metadata
        if usage is None and call_id:
            raise LLMUnavailable("The reply had no token counts, so its cost is unknown.")
        input_tokens = usage["input_tokens"] if usage else 0
        output_tokens = usage["output_tokens"] if usage else 0
        cost = self.config.cost(input_tokens, output_tokens)
        if call_id:
            self.budget.settle(
                call_id, cost, input_tokens=input_tokens, output_tokens=output_tokens
            )

        error = None
        if parsed is None:
            meta = raw.response_metadata
            reason = meta.get("stop_reason") or meta.get("done_reason") or "unknown"
            error = f"No valid structured reply (stop reason: {reason})."
        return {
            "parsed": parsed.model_dump(mode="json") if parsed is not None else None,
            "error": error,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd": cost,
            "latency_s": latency,
        }

    def _explain(self, e: Exception) -> str:
        if self.config.provider == "ollama":
            return (
                f"Could not use the local model: {e}\n"
                f"Check that Ollama is running, then run: ollama pull {self.config.model}"
            )
        if isinstance(e, anthropic.AuthenticationError):
            return "Claude rejected the API key. Check the one in .env."
        return f"{type(e).__name__}: {e}"

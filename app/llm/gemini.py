"""Google Gemini LLM Implementation."""

import asyncio
import json
import logging
import re
import threading
from typing import Any, Dict, List, Optional, Type, TypeVar
from pydantic import BaseModel

from app.config import get_settings
from app.llm.base import (
    BaseLLMClient,
    LLMMessage,
    LLMResponse,
    TokenUsage,
    ToolCallRequest,
    ToolDefinition,
)

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class GeminiLLMClient(BaseLLMClient):
    """Production Gemini LLM Client using Google GenAI SDK with structured output & function calling."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        timeout_seconds: Optional[float] = None,
        max_concurrency: Optional[int] = None,
    ):
        settings = get_settings()
        self.api_key = api_key or settings.gemini_api_key
        # Default to gemini-3.6-flash or configured model
        self.model_name = model_name or settings.gemini_model or "gemini-3.6-flash"
        self.temperature = temperature if temperature is not None else settings.llm_temperature
        self.max_tokens = max_tokens or settings.llm_max_tokens
        self.max_retries = settings.gemini_max_retries
        self.retry_delay_seconds = settings.gemini_retry_delay_seconds
        resolved_timeout = float(
            timeout_seconds if timeout_seconds is not None else settings.llm_timeout_seconds
        )
        if resolved_timeout <= 0:
            raise ValueError("timeout_seconds must be greater than 0")
        self.timeout_seconds = resolved_timeout

        resolved_concurrency = int(
            max_concurrency if max_concurrency is not None else settings.gemini_max_concurrency
        )
        if resolved_concurrency <= 0:
            raise ValueError("max_concurrency must be greater than 0")
        self.max_concurrency = resolved_concurrency

        self._client = None
        self._client_init_lock = threading.Lock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._semaphore: Optional[asyncio.Semaphore] = None
        self._drained_event: Optional[asyncio.Event] = None
        self._active_requests: int = 0
        self._closing: bool = False

    def _get_client(self):
        """Lazy thread-safe client instantiation with configured HTTP timeout (ms)."""
        if self._closing:
            raise RuntimeError("GeminiLLMClient is closing or closed")
        if self._client is None:
            with self._client_init_lock:
                if self._closing:
                    raise RuntimeError("GeminiLLMClient is closing or closed")
                if self._client is None:
                    try:
                        from google import genai
                        from google.genai import types

                        timeout_ms = max(1, int(round(self.timeout_seconds * 1000)))
                        self._client = genai.Client(
                            api_key=self.api_key,
                            http_options=types.HttpOptions(timeout=timeout_ms),
                        )
                    except Exception as e:
                        logger.error(f"Failed to initialize Google GenAI client: {e}")
                        raise
        return self._client

    def _ensure_async_primitives(self) -> tuple[asyncio.Semaphore, asyncio.Event]:
        """Bind concurrency semaphore and drain event to the active event loop."""
        loop = asyncio.get_running_loop()
        if self._semaphore is None or self._drained_event is None or self._loop is not loop:
            self._loop = loop
            self._semaphore = asyncio.Semaphore(self.max_concurrency)
            self._drained_event = asyncio.Event()
            if self._active_requests == 0:
                self._drained_event.set()
        return self._semaphore, self._drained_event

    async def _create_interaction(self, kwargs: Dict[str, Any], *, deadline: float) -> Any:
        """Invoke async Gemini interactions API under bounded concurrency and deadline."""
        if self._closing:
            raise RuntimeError("GeminiLLMClient is closing or closed")

        loop = asyncio.get_running_loop()
        remaining = deadline - loop.time()
        if remaining <= 0:
            raise asyncio.TimeoutError(f"Gemini operation timed out after {self.timeout_seconds}s")

        client = self._get_client()
        semaphore, drained_event = self._ensure_async_primitives()

        acquired = False
        try:
            await asyncio.wait_for(semaphore.acquire(), timeout=remaining)
            acquired = True
            if self._closing:
                raise RuntimeError("GeminiLLMClient is closing or closed")

            remaining_after_wait = deadline - loop.time()
            if remaining_after_wait <= 0:
                raise asyncio.TimeoutError(
                    f"Gemini operation timed out after {self.timeout_seconds}s"
                )

            self._active_requests += 1
            drained_event.clear()
            try:
                return await asyncio.wait_for(
                    client.aio.interactions.create(**kwargs, timeout=remaining_after_wait),
                    timeout=remaining_after_wait,
                )
            except asyncio.CancelledError:
                raise
            finally:
                self._active_requests -= 1
                if self._active_requests == 0:
                    drained_event.set()
        finally:
            if acquired:
                semaphore.release()

    async def aclose(self) -> None:
        """Safely drain active requests and close the underlying async GenAI client."""
        self._closing = True
        if self._active_requests > 0 and self._drained_event is not None:
            await self._drained_event.wait()
        client = self._client
        self._client = None
        if client is not None:
            aio = getattr(client, "aio", None)
            if aio is not None and hasattr(aio, "aclose"):
                await aio.aclose()

    def _format_tools_for_gemini(self, tools: List[ToolDefinition]) -> List[Dict[str, Any]]:
        """Convert ToolDefinitions into Gemini Interactions API function tool format."""
        gemini_tools = []
        for tool in tools:
            gemini_tools.append({
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            })
        return gemini_tools

    @staticmethod
    def _is_rate_limit_error(error: Exception) -> bool:
        """Return True when the Gemini API error represents HTTP 429, RESOURCE_EXHAUSTED, or quota exhaustion."""
        status_code = (
            getattr(error, "status_code", None)
            or getattr(error, "status", None)
            or getattr(error, "code", None)
        )

        if str(status_code) in ("429", "RESOURCE_EXHAUSTED"):
            return True

        error_text = str(error).lower()
        if "429" in error_text:
            return True

        return (
            "quota exceeded" in error_text
            or "resource_exhausted" in error_text
            or "too_many_requests" in error_text
            or "rate limit" in error_text
        )

    def _get_retry_delay(self, error: Exception) -> float:
        """Extract Google's suggested retry delay, falling back to configured delay."""
        error_text = str(error)

        match = re.search(
            r"retry in\s+([0-9]+(?:\.[0-9]+)?)s",
            error_text,
            re.IGNORECASE,
        )

        if match:
            return float(match.group(1))

        return self.retry_delay_seconds

    async def generate(
        self,
        messages: List[LLMMessage],
        system_instruction: Optional[str] = None,
        tools: Optional[List[ToolDefinition]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        previous_interaction_id: Optional[str] = None,
    ) -> LLMResponse:
        """Generate response or function calls from Gemini with support for structured function results."""
        if self._closing:
            raise RuntimeError("GeminiLLMClient is closing or closed")

        # Check if this is a tool-result follow-up turn using previous_interaction_id
        tool_messages = [msg for msg in messages if msg.role == "tool"]

        if previous_interaction_id and tool_messages:
            # Build structured function_result list for Gemini Interactions API
            structured_input: List[Dict[str, Any]] = []
            for msg in tool_messages:
                structured_input.append({
                    "type": "function_result",
                    "name": msg.name,
                    "call_id": msg.tool_call_id,
                    "result": [
                        {
                            "type": "text",
                            "text": msg.content,
                        }
                    ],
                })

            kwargs: Dict[str, Any] = {
                "model": self.model_name,
                "input": structured_input,
                "previous_interaction_id": previous_interaction_id,
            }
        else:
            # Initial interaction or standard text conversation: construct text prompt
            prompt_parts = []
            for msg in messages:
                if msg.role == "system" and not system_instruction:
                    system_instruction = msg.content
                elif msg.role in ("user", "assistant"):
                    prompt_parts.append(msg.content if len(messages) == 1 and msg.role == "user" else f"[{msg.role.upper()}]: {msg.content}")

            combined_input = "\n\n".join(prompt_parts) if prompt_parts else ""

            kwargs: Dict[str, Any] = {
                "model": self.model_name,
                "input": combined_input,
            }

            if system_instruction:
                kwargs["system_instruction"] = system_instruction

            if previous_interaction_id:
                kwargs["previous_interaction_id"] = previous_interaction_id

        # Tools are interaction-scoped and must be re-specified on each turn
        if tools:
            kwargs["tools"] = self._format_tools_for_gemini(tools)

        # Call Gemini Interactions API asynchronously with bounded concurrency, deadline, and 429 retry handling
        interaction = None
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.timeout_seconds

        for attempt in range(self.max_retries + 1):
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise TimeoutError(f"Gemini operation timed out after {self.timeout_seconds}s")

            try:
                interaction = await self._create_interaction(kwargs, deadline=deadline)
                break

            except asyncio.CancelledError:
                raise

            except TimeoutError:
                logger.error("Gemini API call timed out after %.2fs", self.timeout_seconds)
                raise

            except Exception as e:
                if not self._is_rate_limit_error(e):
                    logger.error(f"Gemini API invocation error: {e}")
                    raise

                if attempt >= self.max_retries:
                    logger.error(
                        "Gemini API rate limit persisted after %d retries: %s",
                        self.max_retries,
                        e,
                    )
                    raise

                delay = self._get_retry_delay(e)
                remaining_after = deadline - loop.time()
                if remaining_after <= 0 or delay >= remaining_after:
                    raise TimeoutError(
                        f"Gemini operation timed out after {self.timeout_seconds}s during retry backoff"
                    ) from e

                logger.warning(
                    "Gemini API rate limit (429). "
                    "Retry %d/%d in %.2f seconds.",
                    attempt + 1,
                    self.max_retries,
                    delay,
                )

                await asyncio.sleep(delay)

        # Extract output text and tool calls if any
        content = getattr(interaction, "output_text", None)
        interaction_id = getattr(interaction, "id", None)
        tool_calls: List[ToolCallRequest] = []

        # Check steps for function calls if present
        steps = getattr(interaction, "steps", [])
        for step in steps:
            step_type = getattr(step, "type", None)
            if step_type in ("function_call", "tool_call"):
                fc_name = getattr(step, "name", "")
                fc_args = getattr(step, "arguments", {})
                fc_id = getattr(step, "id", f"call_{fc_name}")
                if isinstance(fc_args, str):
                    try:
                        fc_args = json.loads(fc_args)
                    except Exception:
                        fc_args = {"raw": fc_args}
                tool_calls.append(
                    ToolCallRequest(id=fc_id, name=fc_name, arguments=fc_args)
                )

        # Usage tracking
        usage_obj = getattr(interaction, "usage", None)
        usage = TokenUsage(
            prompt_tokens=getattr(usage_obj, "prompt_tokens", 0) if usage_obj else 0,
            completion_tokens=getattr(usage_obj, "completion_tokens", 0) if usage_obj else 0,
            total_tokens=getattr(usage_obj, "total_tokens", 0) if usage_obj else 0,
        )

        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            usage=usage,
            finish_reason="stop" if not tool_calls else "tool_calls",
            interaction_id=interaction_id,
            raw_response=interaction,
        )



    async def generate_structured(
        self,
        prompt: str,
        response_schema: Type[T],
        system_instruction: Optional[str] = None,
        temperature: Optional[float] = None,
    ) -> T:
        """Generate structured Pydantic output with bounded retry handling."""
        if self._closing:
            raise RuntimeError("GeminiLLMClient is closing or closed")

        json_schema_prompt = (
            f"{prompt}\n\n"
            f"CRITICAL: Respond ONLY with valid JSON matching the following JSON Schema:\n"
            f"{json.dumps(response_schema.model_json_schema(), indent=2)}"
        )

        kwargs: Dict[str, Any] = {
            "model": self.model_name,
            "input": json_schema_prompt,
        }

        if system_instruction:
            kwargs["system_instruction"] = system_instruction

        last_validation_error: Optional[Exception] = None
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.timeout_seconds

        for attempt in range(self.max_retries + 1):
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise TimeoutError(f"Gemini structured operation timed out after {self.timeout_seconds}s")

            try:
                interaction = await self._create_interaction(kwargs, deadline=deadline)

            except asyncio.CancelledError:
                raise

            except TimeoutError:
                logger.error("Gemini structured API call timed out after %.2fs", self.timeout_seconds)
                raise

            except Exception as e:
                if not self._is_rate_limit_error(e):
                    logger.error(f"Gemini structured API invocation error: {e}")
                    raise

                if attempt >= self.max_retries:
                    logger.error(
                        "Gemini structured API rate limit persisted after %d retries: %s",
                        self.max_retries,
                        e,
                    )
                    raise

                delay = self._get_retry_delay(e)
                remaining_after = deadline - loop.time()
                if remaining_after <= 0 or delay >= remaining_after:
                    raise TimeoutError(
                        f"Gemini structured operation timed out after {self.timeout_seconds}s during retry backoff"
                    ) from e

                logger.warning(
                    "Gemini structured API rate limit (429). "
                    "Retry %d/%d in %.2f seconds.",
                    attempt + 1,
                    self.max_retries,
                    delay,
                )

                await asyncio.sleep(delay)
                continue

            raw_text = getattr(interaction, "output_text", "")

            # Clean JSON markdown fences if present
            cleaned_text = raw_text.strip()

            if cleaned_text.startswith("```json"):
                cleaned_text = cleaned_text[7:]
            elif cleaned_text.startswith("```"):
                cleaned_text = cleaned_text[3:]

            if cleaned_text.endswith("```"):
                cleaned_text = cleaned_text[:-3]

            cleaned_text = cleaned_text.strip()

            try:
                return response_schema.model_validate_json(cleaned_text)

            except Exception as e:
                last_validation_error = e

                if attempt >= self.max_retries:
                    logger.error(
                        "Gemini structured output remained invalid after %d retries: %s",
                        self.max_retries,
                        e,
                    )
                    raise

                remaining_after = deadline - loop.time()
                if remaining_after <= 0 or self.retry_delay_seconds >= remaining_after:
                    raise TimeoutError(
                        f"Gemini structured operation timed out after {self.timeout_seconds}s during validation retry"
                    ) from e

                logger.warning(
                    "Gemini returned invalid structured output. "
                    "Retry %d/%d.",
                    attempt + 1,
                    self.max_retries,
                )

                await asyncio.sleep(self.retry_delay_seconds)

        # Defensive fallback; loop should always return or raise.
        if last_validation_error:
            raise last_validation_error

        raise RuntimeError("Structured generation failed unexpectedly.")

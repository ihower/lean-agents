"""OpenAI model implementation."""

import json
from typing import Any

from openai import AsyncOpenAI

from .base import BaseModel


class OpenAIModel(BaseModel):
    """OpenAI API implementation using the responses endpoint."""

    def __init__(self, api_key: str | None = None):
        """
        Initialize OpenAI model.

        Args:
            api_key: OpenAI API key. If not provided, uses OPENAI_API_KEY env var.
        """
        self._client = AsyncOpenAI(api_key=api_key)

    async def fetch_response_stream(
        self, model: str, instructions: str, tools_schema: list, input: list
    ) -> Any:
        """Create streaming response from OpenAI API."""
        return await self._client.responses.create(
            model=model,
            instructions=instructions,
            tools=tools_schema,
            input=input,
            stream=True,
        )

    def is_function_call_item(self, item: Any) -> bool:
        """Check if item is a function call."""
        return getattr(item, "type", None) == "function_call"

    def get_function_call_info(self, item: Any) -> tuple[str, dict, str]:
        """Extract function call info: (name, arguments, call_id)."""
        args = json.loads(item.arguments or "{}")
        return (item.name, args, item.call_id)

    def convert_tool_result(self, name: str, call_id: str, result: Any) -> dict:
        """Convert tool result to OpenAI format."""
        return {
            "type": "function_call_output",
            "call_id": call_id,
            "output": json.dumps(result),
        }

    def is_item_done_event(self, event: Any) -> bool:
        """Check if event signals item completion."""
        return getattr(event, "type", None) == "response.output_item.done"

    def extract_item_from_event(self, event: Any) -> dict:
        """Extract item dict from done event."""
        item_dict = event.item.model_dump(exclude_unset=True)
        item_dict.pop("status", None)
        return item_dict

    def is_response_complete_event(self, event: Any) -> bool:
        """Check if event signals response completion."""
        return getattr(event, "type", None) == "response.completed"

    def extract_usage_from_event(self, event: Any, agent_name: str) -> dict:
        """Extract usage info from completion event."""
        usage = event.response.usage.model_dump()
        usage["agent_name"] = agent_name
        usage["model_name"] = event.response.model
        usage["response_id"] = event.response.id
        return usage

    @property
    def provider_name(self) -> str:
        """Return provider identifier."""
        return "openai"

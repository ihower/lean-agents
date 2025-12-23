"""Gemini model implementation using the Interactions API."""

import json
import os
from typing import Any

from google import genai

from .base import BaseModel


class GeminiModel(BaseModel):
    """Gemini API implementation using the Interactions endpoint."""

    def __init__(self, api_key: str | None = None):
        """
        Initialize Gemini model.

        Args:
            api_key: Gemini API key. If not provided, uses GEMINI_API_KEY or GOOGLE_API_KEY env var.
        """
        # Gemini client doesn't auto-read env var when api_key=None is passed
        if api_key is None:
            api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")

        self._client = genai.Client(api_key=api_key)

        # Track content items during streaming (indexed by content index)
        self._content_items: dict[int, dict] = {}

    async def fetch_response_stream(
        self, model: str, instructions: str, tools_schema: list, input: list
    ) -> Any:
        """Create streaming response from Gemini Interactions API."""
        # Reset content tracking for new stream
        self._content_items = {}

        gemini_input = self._prepare_input(instructions, input)
        gemini_tools = self._prepare_tools(tools_schema)

        return await self._client.aio.interactions.create(
            model=model,
            input=gemini_input,
            tools=gemini_tools if gemini_tools else None,
            stream=True,
        )

    def _prepare_input(self, instructions: str, input: list) -> list:
        """
        Convert OpenAI-style input to Gemini format.

        Prepends system instructions as context if provided.
        Combines consecutive same-role messages into single messages.
        """
        gemini_input = []

        # Add system instructions as the first message if provided
        if instructions:
            gemini_input.append({
                "role": "user",
                "content": [{"type": "text", "text": f"System: {instructions}"}]
            })

        # Convert each input message to Gemini format
        for msg in input:
            gemini_msg = self._convert_message(msg)
            if gemini_msg:
                # Combine consecutive messages with the same role
                if gemini_input and gemini_input[-1]["role"] == gemini_msg["role"]:
                    # Append content parts to the previous message
                    gemini_input[-1]["content"].extend(gemini_msg["content"])
                else:
                    gemini_input.append(gemini_msg)

        return gemini_input

    def _convert_message(self, msg: dict) -> dict | None:
        """Convert a single message to Gemini format."""
        msg_type = msg.get("type")
        role = msg.get("role")

        # Handle thought items (needed for Gemini 3 multi-turn)
        if msg_type == "thought":
            signature = msg.get("signature")
            if signature:
                return {
                    "role": "model",
                    "content": [{"type": "thought", "signature": signature}]
                }
            return None

        # Handle user messages
        if role == "user":
            content = msg.get("content")
            if isinstance(content, str):
                return {
                    "role": "user",
                    "content": [{"type": "text", "text": content}]
                }
            elif isinstance(content, list):
                return {"role": "user", "content": content}
            return {"role": "user", "content": [{"type": "text", "text": str(content)}]}

        # Handle assistant messages (from previous turns)
        # Gemini uses "model" instead of "assistant"
        if msg_type == "message" and role == "assistant":
            content = msg.get("content", [])
            if isinstance(content, list) and content:
                text = content[0].get("text", "")
                return {
                    "role": "model",
                    "content": [{"type": "text", "text": text}]
                }

        # Handle function calls from previous turns
        if msg_type == "function_call":
            return {
                "role": "model",
                "content": [{
                    "type": "function_call",
                    "id": msg.get("id", ""),
                    "name": msg.get("name"),
                    "arguments": msg.get("arguments")
                }]
            }

        # Handle function results (convert to Gemini format)
        if msg_type == "function_result":
            return {
                "role": "user",
                "content": [{
                    "type": "function_result",
                    "name": msg.get("name", ""),
                    "call_id": msg.get("call_id", ""),
                    "result": msg.get("result")
                }]
            }

        return None

    def _prepare_tools(self, tools_schema: list) -> list:
        """
        Convert OpenAI function schema to Gemini format.
        """
        if not tools_schema:
            return []

        gemini_tools = []
        for tool in tools_schema:
            gemini_tool = {
                "type": "function",
                "name": tool.get("name"),
                "description": tool.get("description", ""),
                "parameters": tool.get("parameters", {})
            }
            gemini_tools.append(gemini_tool)

        return gemini_tools

    def is_function_call_item(self, item: Any) -> bool:
        """Check if item is a function call."""
        if isinstance(item, dict):
            return item.get("type") == "function_call"
        return getattr(item, "type", None) == "function_call"

    def get_function_call_info(self, item: Any) -> tuple[str, dict, str]:
        """Extract function call info: (name, arguments, call_id)."""
        if isinstance(item, dict):
            name = item.get("name", "")
            args = item.get("arguments", {})
            call_id = item.get("id", item.get("call_id", ""))
        else:
            name = getattr(item, "name", "")
            args = getattr(item, "arguments", {})
            call_id = getattr(item, "id", "")

        # Gemini may return arguments as dict or string
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except (json.JSONDecodeError, TypeError):
                args = {}

        return (name, args, call_id)

    def convert_tool_result(self, name: str, call_id: str, result: Any) -> dict:
        """Convert tool result to Gemini format."""
        return {
            "type": "function_result",
            "name": name,
            "call_id": call_id,
            "result": result,
        }

    def is_item_done_event(self, event: Any) -> bool:
        """Check if event signals item completion."""
        event_type = getattr(event, "event_type", None)

        # content.stop signals a content item is complete
        if event_type == "content.stop":
            return True

        # Also handle content.start to track new items
        if event_type == "content.start":
            self._handle_content_start(event)

        # Handle content.delta to accumulate content
        if event_type == "content.delta":
            self._handle_content_delta(event)

        return False

    def _handle_content_start(self, event: Any) -> None:
        """Initialize tracking for a new content item."""
        index = getattr(event, "index", 0)
        content = getattr(event, "content", None)

        if content is None:
            return

        # Content can be an object or a dict
        if isinstance(content, dict):
            content_type = content.get("type", "text")
        else:
            content_type = getattr(content, "type", "text")

        if content_type == "thought":
            # Keep thought content for multi-turn (Gemini 3 requires thought_signature)
            self._content_items[index] = {
                "type": "thought",
                "signature": getattr(content, "signature", None),
            }
        elif content_type == "text":
            self._content_items[index] = {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": ""}]
            }
        elif content_type == "function_call":
            # Function call - get initial info from content (may be dict or object)
            if isinstance(content, dict):
                call_id = content.get("id", "")
                name = content.get("name", "")
                args = content.get("arguments", {})
            else:
                call_id = getattr(content, "id", "")
                name = getattr(content, "name", "")
                args = getattr(content, "arguments", {})

            self._content_items[index] = {
                "type": "function_call",
                "name": name,
                "arguments": args,
                "id": call_id,
            }

    def _handle_content_delta(self, event: Any) -> None:
        """Accumulate content from delta events."""
        index = getattr(event, "index", 0)
        delta = getattr(event, "delta", None)

        if delta is None or index not in self._content_items:
            return

        item = self._content_items[index]

        # Skip thought content
        if item.get("skip"):
            return

        delta_type = getattr(delta, "type", None)

        if delta_type == "thought_signature":
            # Accumulate thought signature
            if item.get("type") == "thought":
                item["signature"] = getattr(delta, "signature", None)

        elif delta_type == "text":
            # Accumulate text
            text = getattr(delta, "text", "")
            if item.get("type") == "message":
                item["content"][0]["text"] += text

        elif delta_type == "function_call":
            # Update function call info
            if name := getattr(delta, "name", None):
                item["name"] = name
            if args := getattr(delta, "arguments", None):
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except (json.JSONDecodeError, TypeError):
                        pass
                item["arguments"] = args
            if call_id := getattr(delta, "id", None):
                item["id"] = call_id

    def extract_item_from_event(self, event: Any) -> dict:
        """Extract completed item from content.stop event."""
        index = getattr(event, "index", 0)

        if index in self._content_items:
            item = self._content_items[index]

            # Skip empty text messages
            if item.get("type") == "message":
                content = item.get("content", [])
                if content and content[0].get("text", "").strip() == "":
                    return {"type": "empty", "skip": True}

            return item

        # Fallback: skip empty items
        return {"type": "empty", "skip": True}

    def is_response_complete_event(self, event: Any) -> bool:
        """Check if event signals response completion."""
        event_type = getattr(event, "event_type", None)
        return event_type == "interaction.complete"

    def extract_usage_from_event(self, event: Any, agent_name: str) -> dict:
        """Extract usage info from interaction.complete event."""
        usage = {"agent_name": agent_name}

        interaction = getattr(event, "interaction", None)
        if interaction is None:
            return usage

        # Get usage from interaction
        interaction_usage = getattr(interaction, "usage", None)
        if interaction_usage:
            usage["input_tokens"] = getattr(interaction_usage, "total_input_tokens", 0)
            usage["output_tokens"] = getattr(interaction_usage, "total_output_tokens", 0)
            usage["total_tokens"] = getattr(interaction_usage, "total_tokens", 0)

        # Get model name and response ID
        usage["model_name"] = getattr(interaction, "model", "")
        usage["response_id"] = getattr(interaction, "id", "")

        return usage

    @property
    def provider_name(self) -> str:
        """Return provider identifier."""
        return "gemini"

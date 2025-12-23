"""Base model abstraction for multi-provider support."""

from abc import ABC, abstractmethod
from typing import Any


class BaseModel(ABC):
    """Abstract base class for model providers (OpenAI, Gemini, etc.)."""

    @abstractmethod
    async def fetch_response_stream(
        self, model: str, instructions: str, tools_schema: list, input: list
    ) -> Any:
        """
        Create streaming response from the API.

        Args:
            model: Model name/identifier
            instructions: System instructions for the model
            tools_schema: List of tool/function schemas
            input: Conversation history as list of message dicts

        Returns:
            Async iterator of streaming events
        """
        pass

    @abstractmethod
    def is_function_call_item(self, item: Any) -> bool:
        """Check if item is a function call."""
        pass

    @abstractmethod
    def get_function_call_info(self, item: Any) -> tuple[str, dict, str]:
        """
        Extract function call information from item.

        Returns:
            Tuple of (function_name, arguments_dict, call_id)
        """
        pass

    @abstractmethod
    def convert_tool_result(self, name: str, call_id: str, result: Any) -> dict:
        """
        Convert tool execution result to provider-specific format.

        Args:
            name: Function name
            call_id: The call ID from the function call
            result: The result of executing the function

        Returns:
            Dict in provider-specific format for sending back to API
        """
        pass

    @abstractmethod
    def is_item_done_event(self, event: Any) -> bool:
        """Check if event signals an item (message/function_call) is complete."""
        pass

    @abstractmethod
    def extract_item_from_event(self, event: Any) -> dict:
        """Extract item dict from a done event."""
        pass

    @abstractmethod
    def is_response_complete_event(self, event: Any) -> bool:
        """Check if event signals the full response is complete."""
        pass

    @abstractmethod
    def extract_usage_from_event(self, event: Any, agent_name: str) -> dict:
        """
        Extract usage info from completion event.

        Args:
            event: The completion event
            agent_name: Name of the agent for tracking

        Returns:
            Dict with usage metrics and metadata
        """
        pass

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Return provider identifier (e.g., 'openai', 'gemini')."""
        pass

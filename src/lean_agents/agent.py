from typing import Any, Callable

from .utils.schema import fn_to_schema


class Agent:
    """
    A lightweight AI agent configuration object.

    Agent holds the configuration for an AI agent including instructions,
    model selection, and available tools. It does not execute requests directly;
    use AsyncRunner to run the agent.

    Attributes:
        name: Name of the agent
        instructions: System instructions for the agent
        model: The model to use (e.g., "gpt-4.1-mini" for OpenAI, "gemini-2.5-flash" for Gemini)
        provider: The model provider ("openai" or "gemini")
        api_key: API key (optional, uses env var if not provided)
        tools: Dictionary mapping function names to callable functions
        tools_schema: List of function schemas for the API

    Example:
        >>> def add(a: int, b: int) -> int:
        ...     '''Add two numbers together.'''
        ...     return a + b
        >>> agent = Agent(
        ...     instructions="You are a helpful assistant.",
        ...     tools=[add],
        ...     model="gpt-4.1-mini"
        ... )
        >>> runner = AsyncRunner()
        >>> result = await runner.run(agent, "What is 2 + 3?")
    """

    name: str = ""
    instructions: str = ""
    model: str = "gpt-4.1-mini"
    provider: str = "openai"
    api_key: str | None = None
    tools: dict[str, Callable] = {}
    tools_schema: list[dict[str, Any]] = []

    def __init__(
        self,
        instructions: str,
        tools: list[Callable],
        name: str = "",
        model: str = "gpt-4.1-mini",
        provider: str = "openai",
        api_key: str | None = None,
    ):
        """
        Initialize an Agent configuration.

        Args:
            instructions: System instructions that guide the agent's behavior
            tools: List of callable functions that the agent can use
            name: Name of the agent (optional)
            model: Model name (default: "gpt-4.1-mini")
            provider: Model provider - "openai" or "gemini" (default: "openai")
            api_key: API key (if not provided, uses OPENAI_API_KEY or GEMINI_API_KEY env var)
        """
        self.name = name
        self.instructions = instructions
        self.model = model
        self.provider = provider
        self.api_key = api_key
        self.tools = {fn.__name__: fn for fn in tools}
        self.tools_schema = [fn_to_schema(fn) for fn in tools]

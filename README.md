# Lean Agents

A lightweight Python library for building AI agents with function calling capabilities using OpenAI's API.

## Features

- **Separation of Concerns** - Agent configuration separate from execution logic
- **Async/Await Support** - Built with asyncio for efficient concurrent operations
- **Automatic Schema Generation** - Convert Python functions to OpenAI function calling schemas
- **Multiple Tools** - Support for multiple tools/functions per agent
- **Type-Safe** - Full type hints support for better IDE integration
- **Streaming Responses** - Real-time response processing with `run_streamed()`
- **Multi-turn Conversations** - Built-in support via `to_input_list()`

## Installation

```bash
# Using uv (recommended)
uv add lean-agents

# Using pip
pip install lean-agents
```

## Quick Start

```python
import asyncio
from lean_agents import Agent, Runner

def add(a: int, b: int) -> int:
    """Add two numbers together and return the result."""
    return int(a) + int(b)

async def main():
    agent = Agent(
        name="MathAssistant",
        instructions="You are a helpful assistant that can handle adding numbers.",
        tools=[add],
    )

    result = await Runner.run(agent, "What is 123 + 456?")
    print(result.final_output)

asyncio.run(main())
```

## Usage

### Defining Tools

Tools are simple Python functions with type hints and docstrings:

```python
def multiply(a: int, b: int) -> int:
    """Multiply two numbers together."""
    return int(a) * int(b)

def get_weather(city: str) -> str:
    """Get the weather for a city."""
    return f"Weather in {city}: Sunny, 25°C"
```

### Creating an Agent

```python
agent = Agent(
    name="MyAgent",                    # Optional: agent name for tracking
    instructions="Your instructions",
    tools=[multiply, get_weather],
    model="gpt-4.1-mini",              # Optional: defaults to gpt-4.1-mini
    api_key="your-api-key"             # Optional: uses OPENAI_API_KEY env var
)
```

### Running the Agent

```python
async def run_example():
    result = await Runner.run(agent, "What is 15 times 23?")

    print(result.final_output)      # The final text response
    print(result.new_items)         # All generated items (messages, function calls, etc.)
    print(result.usages)            # Token usage information
```

### Streaming Responses

Use `run_streamed()` for real-time streaming:

```python
from openai.types.responses import ResponseTextDeltaEvent

async def stream_example():
    result = Runner.run_streamed(agent, "Tell me a joke")

    async for event in result.stream_events():
        if event.type == "raw_response_event":
            if isinstance(event.data, ResponseTextDeltaEvent):
                print(event.data.delta, end="", flush=True)

    print(result.final_output)
```

### Multi-turn Conversations

Use `to_input_list()` to continue conversations:

```python
async def multi_turn_example():
    # First turn
    result1 = await Runner.run(agent, "What is 10 + 20?")
    print(result1.final_output)  # "30"

    # Second turn - continue the conversation
    new_input = result1.to_input_list() + [
        {"role": "user", "content": "Now multiply that by 2"}
    ]
    result2 = await Runner.run(agent, new_input)
    print(result2.final_output)  # "60"
```

## Examples

See the `examples/` directory:

- `basic_example.py` - Simple tool usage and multi-turn conversation
- `advanced_example.py` - Multiple tools and complex interactions
- `stream_example.py` - Streaming responses

```bash
uv run examples/basic_example.py
```

## API Reference

### Agent

```python
Agent(
    instructions: str,
    tools: list[Callable],
    name: str = "",
    model: str = "gpt-4.1-mini",
    api_key: str | None = None
)
```

**Parameters:**
- `instructions`: System instructions that guide the agent's behavior
- `tools`: List of callable functions that the agent can use
- `name`: Name of the agent (optional, used in usage tracking)
- `model`: OpenAI model name (default: "gpt-4.1-mini")
- `api_key`: OpenAI API key (if not provided, uses OPENAI_API_KEY env var)

### Runner

#### `async run(agent, input) -> RunResult`

Run the agent and wait for completion.

```python
result = await Runner.run(agent, "Your question here")
```

#### `run_streamed(agent, input) -> StreamedRunResult`

Run the agent with streaming events.

```python
result = Runner.run_streamed(agent, "Your question here")
async for event in result.stream_events():
    # Handle events
    pass
print(result.final_output)
```

### RunResult

Returned by `Runner.run()`.

**Attributes:**
- `final_output` (str): The final text response
- `original_input` (list[dict]): The original input
- `new_items` (list[dict]): Generated items (messages, function calls, outputs)
- `usages` (list[dict]): Token usage info with `agent_name`, `model_name`, `response_id`

**Methods:**
- `to_input_list()`: Get complete conversation history for multi-turn

### StreamedRunResult

Returned by `Runner.run_streamed()`.

**Methods:**
- `stream_events()`: Async iterator yielding `StreamEvent` objects

**Attributes (available after streaming completes):**
- `final_output`, `original_input`, `new_items`, `usages`, `to_input_list()`

**Event types:**
- `raw_response_event`: Raw OpenAI API events (includes text deltas)
- `run_item_stream_event`: When an item completes
- `agent_run_completed`: When the run finishes

## Requirements

- Python >= 3.10
- openai >= 1.0.0

## Development

```bash
# Clone the repository
git clone https://github.com/yourusername/lean-agents.git
cd lean-agents

# Install with development dependencies
uv sync --extra dev

# Run tests
uv run pytest tests/ -v

# Format code
uv run black src/

# Lint code
uv run ruff check src/
```

## License

MIT License

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

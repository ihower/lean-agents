"""
Streaming example using Runner.run_streamed().

This demonstrates how to:
1. Stream raw response events token-by-token
2. Handle run item events (message, function_call completed)
3. Access final output after streaming completes
"""

import asyncio

from openai.types.responses import ResponseTextDeltaEvent

from lean_agents import Agent, Runner


def add(a: int, b: int) -> int:
    """Add two numbers together and return the result."""
    return int(a) + int(b)


async def main():
    agent = Agent(
        name="StreamingAssistant",
        instructions="You are a helpful assistant. Be concise.",
        tools=[add],
    )

    print("=== Streaming Example ===\n")

    # Run with streaming
    result = Runner.run_streamed(agent, "Tell me a short joke, then calculate 42 + 58.")

    print("Streaming response:\n")

    async for event in result.stream_events():
        # Stream text token-by-token
        if event.type == "raw_response_event":
            if isinstance(event.data, ResponseTextDeltaEvent):
                print(event.data.delta, end="", flush=True)

        # Log when items are completed
        elif event.type == "run_item_stream_event":
            item = event.data
            if item.get("type") == "function_call":
                print(f"\n[Tool called: {item.get('name')}]")

        elif event.type == "agent_run_completed":
            print("\n\n[Run completed]")

    # After streaming, access final results
    print("\n" + "=" * 50)
    print("Final Output:", result.final_output)
    print("=" * 50)
    print("\nUsages:", result.usages)


if __name__ == "__main__":
    asyncio.run(main())

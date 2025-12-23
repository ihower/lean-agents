"""
Streaming example using Runner.run_streamed() with Gemini.

This demonstrates how to:
1. Stream raw response events from Gemini
2. Handle run item events (message, function_call completed)
3. Access final output after streaming completes

Requirements:
    Set GEMINI_API_KEY environment variable or pass api_key to Agent.
"""

import asyncio

from lean_agents import Agent, Runner


def add(a: int, b: int) -> int:
    """Add two numbers together and return the result."""
    return int(a) + int(b)


async def main():
    agent = Agent(
        name="GeminiStreamingAssistant",
        instructions="You are a helpful assistant. Be concise.",
        tools=[add],
        model="gemini-2.5-flash",
        provider="gemini",
    )

    print("=== Gemini Streaming Example ===\n")

    # Run with streaming
    result = Runner.run_streamed(agent, "Tell me a short joke, then calculate 42 + 58.")

    print("Streaming response:\n")

    async for event in result.stream_events():
        # Stream raw events - structure varies by provider
        if event.type == "raw_response_event":
            # Try to extract text delta from Gemini events
            data = event.data
            # Gemini streaming may have different event structures
            if hasattr(data, "delta") and hasattr(data.delta, "text"):
                print(data.delta.text, end="", flush=True)
            elif hasattr(data, "text"):
                print(data.text, end="", flush=True)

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

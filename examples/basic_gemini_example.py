"""
Basic example of using Agent with Runner and Gemini.

This demonstrates how to:
1. Define a tool function with type hints and docstring
2. Create an Agent with Gemini as the provider
3. Run the agent asynchronously with Runner.run()
4. Use to_input_list() for multi-turn conversations

Requirements:
    Set GEMINI_API_KEY environment variable or pass api_key to Agent.
"""

import asyncio

from lean_agents import Agent, Runner


def add(a: int, b: int) -> int:
    """Add two numbers together and return the result."""
    return int(a) + int(b)


async def main():
    # Create an agent with Gemini provider
    agent = Agent(
        name="Gemini Agent",
        instructions="You are a helpful assistant that can handle adding numbers with tool `add`.",
        tools=[add],
        model="gemini-3-flash-preview",
        provider="gemini",
    )

    # First turn
    result = await Runner.run(agent, "123122+3532434 等於多少? 請用 add 工具")

    print("\n" + "=" * 50)
    print("First Answer:", result.final_output)
    print("=" * 50)

    print("\nConversation history:")
    print(result.to_input_list())

    # Second turn - continue conversation using to_input_list()
    new_input = result.to_input_list() + [
        {"role": "user", "content": "再加上 1000000"}
    ]
    result2 = await Runner.run(agent, new_input)

    print("\n" + "=" * 50)
    print("Second Answer:", result2.final_output)
    print("=" * 50)

    print("\nUsages:", result.usages)


if __name__ == "__main__":
    asyncio.run(main())

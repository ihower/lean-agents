import json
from typing import Any

from openai import AsyncOpenAI

from .agent import Agent


class RunResult:
    """
    Result object returned by Runner.run().

    Attributes:
        original_input: The original input passed to Runner.run()
        new_items: New items generated during this run (response items + tool outputs)
        usages: List of usage information from each API call
    """

    def __init__(self, original_input: list[dict], new_items: list[dict], usages: list[dict]):
        self.original_input = original_input
        self.new_items = new_items
        self.usages = usages

    @property
    def final_output(self) -> str:
        """Get the final text response from the agent."""
        return self.new_items[-1]["content"][0]["text"]

    def to_input_list(self) -> list[dict]:
        """
        Get complete conversation history for multi-turn conversations.

        Returns:
            List of items that can be passed as input to Runner.run()

        Example:
            >>> result = await Runner.run(agent, "Hello")
            >>> new_input = result.to_input_list() + [{"role": "user", "content": "Follow up"}]
            >>> result2 = await Runner.run(agent, new_input)
        """
        return self.original_input + self.new_items


class Runner:
    """
    Runner for executing Agent interactions.

    Example:
        >>> agent = Agent(instructions="...", tools=[add])
        >>> result = await Runner.run(agent, "What is 2 + 3?")
        >>> print(result.final_output)
    """

    @staticmethod
    def _get_client(agent: Agent):
        """Get OpenAI async client."""
        return AsyncOpenAI(api_key=agent.api_key)

    @staticmethod
    def _handle_function_call_item(
        item, agent: Agent
    ) -> list[dict[str, Any]]:
        """
        Handle different types of response items from OpenAI.

        Args:
            item: Response item from OpenAI stream
            agent: The Agent configuration with tools

        Returns:
            List of function call outputs to send back to the API
        """
        if item.type == "reasoning":
            return []

        if item.type == "message":
            return []

        if item.type == "function_call":
            args = json.loads(item.arguments or "{}")
            result = (
                agent.tools[item.name](**args) if args else agent.tools[item.name]()
            )

            return [
                {
                    "type": "function_call_output",
                    "call_id": item.call_id,
                    "output": json.dumps(result),
                }
            ]

        return []

    @staticmethod
    async def run(agent: Agent, input: str | list) -> RunResult:
        """
        Run the agent asynchronously.

        Args:
            agent: The Agent configuration to run
            input: The user's input text or list of input items

        Returns:
            RunResult object with final_output and items

        Example:
            >>> agent = Agent(instructions="...", tools=[add])
            >>> result = await Runner.run(agent, "What is 5 + 7?")
            >>> print(result.final_output)
            '12'
        """
        if isinstance(input, str):
            original_input = [{"role": "user", "content": input}]
        else:
            original_input = list(input)  # copy to avoid modifying original

        client = Runner._get_client(agent)
        turn_input = list(original_input)
        new_items = []
        usages = []
        has_function_call = False

        while turn_input:
            stream = await client.responses.create(
                model=agent.model,
                instructions=agent.instructions,
                tools=agent.tools_schema,
                input=turn_input,
                stream=True,
            )
            has_function_call = False

            async for event in stream:
                if event.type == "response.output_item.done":
                    item = event.item
                    item_dict = item.model_dump(exclude_unset=True)
                    item_dict.pop("status", None)  # Remove status field not accepted by API
                    new_items.append(item_dict)

                    func_output = Runner._handle_function_call_item(item, agent)
                    if func_output:
                        has_function_call = True
                        new_items += func_output

                if event.type == "response.completed":
                    usage = event.response.usage.model_dump()
                    usage["agent_name"] = agent.name
                    usage["model_name"] = event.response.model
                    usage["response_id"] = event.response.id
                    usages.append(usage)

            # If there were function calls, continue with full context
            if has_function_call:
                turn_input = original_input + new_items
            else:
                turn_input = []

        return RunResult(original_input=original_input, new_items=new_items, usages=usages)

import json
from dataclasses import dataclass
from typing import Any, AsyncIterator

from openai import AsyncOpenAI

from .agent import Agent


@dataclass
class StreamEvent:
    """Event emitted during streaming."""

    type: str
    data: Any = None


class StreamedRunResult:
    """
    Result object returned by Runner.run_streamed().

    Provides streaming access to events and final results after completion.
    """

    def __init__(self, agent: Agent, original_input: list[dict], client: AsyncOpenAI):
        self._agent = agent
        self._original_input = original_input
        self._client = client
        self._new_items: list[dict] = []
        self._usages: list[dict] = []
        self._completed = False
        self._model_name = agent.model

    @property
    def original_input(self) -> list[dict]:
        return self._original_input

    @property
    def new_items(self) -> list[dict]:
        return self._new_items

    @property
    def usages(self) -> list[dict]:
        return self._usages

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def final_output(self) -> str:
        """Get the final text response from the agent."""
        if not self._completed:
            raise RuntimeError("Cannot access final_output before streaming completes")
        return self._new_items[-1]["content"][0]["text"]

    def to_input_list(self) -> list[dict]:
        """Get complete conversation history for multi-turn conversations."""
        if not self._completed:
            raise RuntimeError("Cannot access to_input_list before streaming completes")
        provider_data = {"model_name": self._model_name, "provider": "openai"}
        result = []
        for item in self._original_input + self._new_items:
            item_copy = dict(item)
            item_copy["provider_data"] = provider_data
            result.append(item_copy)
        return result

    async def stream_events(self) -> AsyncIterator[StreamEvent]:
        """
        Stream events from the agent execution.

        Yields:
            StreamEvent objects with type and data

        Event types:
            - "raw_response_event": Raw event from OpenAI API
            - "run_item_stream_event": When an item (message, function_call) is completed
            - "agent_run_completed": When the entire run is completed
        """
        turn_input = list(self._original_input)
        has_function_call = False

        while turn_input:
            stream = await self._client.responses.create(
                model=self._agent.model,
                instructions=self._agent.instructions,
                tools=self._agent.tools_schema,
                input=turn_input,
                stream=True,
            )
            has_function_call = False

            async for event in stream:
                # Yield raw event
                yield StreamEvent(type="raw_response_event", data=event)

                if event.type == "response.output_item.done":
                    item = event.item
                    item_dict = item.model_dump(exclude_unset=True)
                    item_dict.pop("status", None)
                    self._new_items.append(item_dict)

                    # Yield item completion event
                    yield StreamEvent(type="run_item_stream_event", data=item_dict)

                    func_output = Runner._handle_function_call_item(item, self._agent)
                    if func_output:
                        has_function_call = True
                        self._new_items += func_output

                if event.type == "response.completed":
                    usage = event.response.usage.model_dump()
                    usage["agent_name"] = self._agent.name
                    usage["model_name"] = event.response.model
                    usage["response_id"] = event.response.id
                    self._usages.append(usage)

            if has_function_call:
                turn_input = self._original_input + self._new_items
            else:
                turn_input = []

        self._completed = True
        yield StreamEvent(type="agent_run_completed", data=None)


class RunResult:
    """
    Result object returned by Runner.run().

    Attributes:
        original_input: The original input passed to Runner.run()
        new_items: New items generated during this run (response items + tool outputs)
        usages: List of usage information from each API call
        model_name: The model used for this run
    """

    def __init__(self, original_input: list[dict], new_items: list[dict], usages: list[dict], model_name: str):
        self.original_input = original_input
        self.new_items = new_items
        self.usages = usages
        self.model_name = model_name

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
        provider_data = {"model_name": self.model_name, "provider": "openai"}
        result = []
        for item in self.original_input + self.new_items:
            item_copy = dict(item)
            item_copy["provider_data"] = provider_data
            result.append(item_copy)
        return result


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
        streamed = Runner.run_streamed(agent, input)

        # Consume all events to complete the run
        async for _ in streamed.stream_events():
            pass

        return RunResult(
            original_input=streamed.original_input,
            new_items=streamed.new_items,
            usages=streamed.usages,
            model_name=streamed.model_name,
        )

    @staticmethod
    def run_streamed(agent: Agent, input: str | list) -> StreamedRunResult:
        """
        Run the agent with streaming events.

        Args:
            agent: The Agent configuration to run
            input: The user's input text or list of input items

        Returns:
            StreamedRunResult object that can be iterated for events

        Example:
            >>> agent = Agent(instructions="...", tools=[add])
            >>> result = Runner.run_streamed(agent, "Tell me a joke")
            >>> async for event in result.stream_events():
            ...     if event.type == "raw_response_event":
            ...         print(event.data)
            >>> print(result.final_output)
        """
        if isinstance(input, str):
            original_input = [{"role": "user", "content": input}]
        else:
            # Strip provider_data from input items (it's for tracking, not for API)
            original_input = []
            for item in input:
                item_copy = dict(item)
                item_copy.pop("provider_data", None)
                original_input.append(item_copy)

        client = Runner._get_client(agent)
        return StreamedRunResult(agent=agent, original_input=original_input, client=client)

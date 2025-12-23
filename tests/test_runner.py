"""
Tests for Runner.run() and Runner.run_streamed().

These tests make real API calls to OpenAI.
"""

import pytest

from openai.types.responses import ResponseTextDeltaEvent

from lean_agents import Agent, Runner, RunResult, StreamedRunResult


def add(a: int, b: int) -> int:
    """Add two numbers together."""
    return int(a) + int(b)


def multiply(a: int, b: int) -> int:
    """Multiply two numbers together."""
    return int(a) * int(b)


@pytest.fixture
def agent():
    """Create a test agent with math tools."""
    return Agent(
        name="TestAgent",
        instructions="You are a helpful assistant. Use tools when asked to calculate.",
        tools=[add, multiply],
    )


@pytest.fixture
def agent_no_tools():
    """Create a test agent without tools."""
    return Agent(
        name="SimpleAgent",
        instructions="You are a helpful assistant. Be very concise, reply in one sentence.",
        tools=[],
    )


class TestRunnerRun:
    """Tests for Runner.run()"""

    @pytest.mark.asyncio
    async def test_run_simple_message(self, agent_no_tools):
        """Test simple message without tools - checks result, to_input_list, and usages."""
        result = await Runner.run(agent_no_tools, "Say hello")

        # Check result type and content
        assert isinstance(result, RunResult)
        assert isinstance(result.final_output, str)
        assert len(result.final_output) > 0
        assert len(result.new_items) > 0

        # Check to_input_list
        input_list = result.to_input_list()
        assert isinstance(input_list, list)
        assert len(input_list) > 0
        assert input_list[0]["role"] == "user"
        assert input_list[0]["content"] == "Say hello"

        # Check usages
        assert len(result.usages) > 0
        assert "agent_name" in result.usages[0]
        assert "model_name" in result.usages[0]
        assert "response_id" in result.usages[0]

    @pytest.mark.asyncio
    async def test_run_with_tool_call_and_multi_turn(self, agent):
        """Test tool calls, usages metadata, and multi-turn conversation."""
        # First turn with tool call
        result1 = await Runner.run(agent, "What is 10 + 20? Use the add tool.")

        assert isinstance(result1, RunResult)
        assert "30" in result1.final_output

        # Check that function_call and function_call_output are in new_items
        item_types = [item.get("type") for item in result1.new_items]
        assert "function_call" in item_types
        assert "function_call_output" in item_types

        # Check usages metadata
        assert len(result1.usages) > 0
        for usage in result1.usages:
            assert "agent_name" in usage
            assert "model_name" in usage
            assert "response_id" in usage
            assert "input_tokens" in usage
            assert "output_tokens" in usage

        # Second turn - continue conversation
        new_input = result1.to_input_list() + [
            {"role": "user", "content": "Now multiply that result by 2. Use the multiply tool."}
        ]
        result2 = await Runner.run(agent, new_input)
        assert "60" in result2.final_output


class TestRunnerRunStreamed:
    """Tests for Runner.run_streamed()"""

    @pytest.mark.asyncio
    async def test_run_streamed_simple_message(self, agent_no_tools):
        """Test streaming without tools - checks events, text deltas, and final output."""
        result = Runner.run_streamed(agent_no_tools, "Say hello")

        # Check return type
        assert isinstance(result, StreamedRunResult)

        # Before streaming, final_output should raise error
        with pytest.raises(RuntimeError):
            _ = result.final_output

        # Collect events and text deltas
        events = []
        text_deltas = []
        async for event in result.stream_events():
            events.append(event)
            if event.type == "raw_response_event":
                if isinstance(event.data, ResponseTextDeltaEvent):
                    text_deltas.append(event.data.delta)

        # Check event types
        event_types = [e.type for e in events]
        assert "raw_response_event" in event_types
        assert "run_item_stream_event" in event_types
        assert "agent_run_completed" in event_types

        # Check text deltas
        assert len(text_deltas) > 0
        combined = "".join(text_deltas)
        assert len(combined) > 0

        # After streaming, final_output should be accessible
        assert isinstance(result.final_output, str)
        assert len(result.final_output) > 0

        # Check usages
        assert len(result.usages) > 0
        assert result.usages[0]["agent_name"] == "SimpleAgent"

    @pytest.mark.asyncio
    async def test_run_streamed_with_tool_call(self, agent):
        """Test streaming with tool calls - checks function call events, result, and usages."""
        result = Runner.run_streamed(agent, "What is 8 + 12? Use the add tool.")

        function_call_events = []
        async for event in result.stream_events():
            if event.type == "run_item_stream_event":
                if event.data.get("type") == "function_call":
                    function_call_events.append(event)

        # Should have at least one function call event
        assert len(function_call_events) > 0

        # Check final output contains correct answer
        assert "20" in result.final_output

        # Check usages
        assert len(result.usages) > 0
        assert result.usages[0]["agent_name"] == "TestAgent"
        assert "input_tokens" in result.usages[0]
        assert "output_tokens" in result.usages[0]

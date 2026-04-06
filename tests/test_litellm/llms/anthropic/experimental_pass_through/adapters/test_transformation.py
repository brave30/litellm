"""
Tests for _translate_streaming_openai_chunk_to_anthropic

Regression test for https://github.com/BerriAI/litellm/issues/25172
When an OpenAI streaming chunk has delta.tool_calls=[] (empty list) AND
delta.content='Hello', the function should return text_delta, not input_json_delta.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.abspath("../../../../.."))

from litellm.llms.anthropic.experimental_pass_through.adapters.transformation import (
    LiteLLMAnthropicMessagesAdapter,
)
from litellm.types.utils import (
    ChatCompletionDeltaToolCall,
    Delta,
    Function,
    StreamingChoices,
)


def test_none_tool_calls_with_content_returns_text_delta():
    """
    When delta.tool_calls is None and delta.content is present,
    the result should be a text_delta with the content text.
    """
    adapter = LiteLLMAnthropicMessagesAdapter()

    choices = [
        StreamingChoices(
            finish_reason=None,
            index=0,
            delta=Delta(
                content="Hello",
                role="assistant",
                tool_calls=None,
            ),
        )
    ]

    event_type, block = adapter._translate_streaming_openai_chunk_to_anthropic(choices)

    assert event_type == "text_delta"
    assert block["type"] == "text_delta"
    assert block["text"] == "Hello"


def test_empty_tool_calls_with_content_returns_text_delta():
    """
    Regression test for #25172: when delta.tool_calls is an empty list
    and delta.content is present, the result should be text_delta, not input_json_delta.
    """
    adapter = LiteLLMAnthropicMessagesAdapter()

    choices = [
        StreamingChoices(
            finish_reason=None,
            index=0,
            delta=Delta(
                content="Hello",
                role="assistant",
                tool_calls=[],
            ),
        )
    ]

    event_type, block = adapter._translate_streaming_openai_chunk_to_anthropic(choices)

    assert event_type == "text_delta", (
        f"Expected 'text_delta' but got '{event_type}'. "
        "Empty tool_calls list should not produce input_json_delta."
    )
    assert block["type"] == "text_delta"
    assert block["text"] == "Hello"


def test_actual_tool_call_returns_input_json_delta():
    """
    When delta.tool_calls contains a real tool call and content is None,
    the result should be input_json_delta.
    """
    adapter = LiteLLMAnthropicMessagesAdapter()

    choices = [
        StreamingChoices(
            finish_reason=None,
            index=0,
            delta=Delta(
                content=None,
                role="assistant",
                tool_calls=[
                    ChatCompletionDeltaToolCall(
                        id="call_abc123",
                        function=Function(
                            arguments='{"location": "Boston"}',
                            name="get_weather",
                        ),
                        type="function",
                        index=0,
                    )
                ],
            ),
        )
    ]

    event_type, block = adapter._translate_streaming_openai_chunk_to_anthropic(choices)

    assert event_type == "input_json_delta"
    assert block["type"] == "input_json_delta"
    assert block["partial_json"] == '{"location": "Boston"}'

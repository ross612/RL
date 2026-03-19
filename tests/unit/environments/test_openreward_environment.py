# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for OpenReward environment integration.

These tests mock the OpenReward SDK to test tool call parsing,
step() logic, session management, and error handling without
requiring an actual OpenReward API key or network access.
"""

from nemo_rl.environments.openreward_environment import (
    parse_tool_call_json,
    parse_tool_call_xml,
)


# ============================================================================
# Tool call parsing tests
# ============================================================================


class TestParseToolCallXML:
    """Tests for XML-format tool call parsing."""

    def test_valid_tool_call(self):
        text = '<tool_call>{"name": "bash", "arguments": {"command": "ls"}}</tool_call>'
        name, args = parse_tool_call_xml(text)
        assert name == "bash"
        assert args == {"command": "ls"}

    def test_valid_tool_call_with_thinking(self):
        text = (
            "Let me think about this... I should list the files.\n\n"
            '<tool_call>{"name": "bash", "arguments": {"command": "ls -la"}}</tool_call>'
        )
        name, args = parse_tool_call_xml(text)
        assert name == "bash"
        assert args == {"command": "ls -la"}

    def test_tool_call_without_close_tag(self):
        """Close tag is the stop string and may be stripped."""
        text = '<tool_call>{"name": "answer", "arguments": {"response": "42"}}'
        name, args = parse_tool_call_xml(text)
        assert name == "answer"
        assert args == {"response": "42"}

    def test_tool_call_no_arguments(self):
        text = '<tool_call>{"name": "view"}</tool_call>'
        name, args = parse_tool_call_xml(text)
        assert name == "view"
        assert args == {}

    def test_no_tool_call(self):
        text = "I think the answer is 42. Let me explain..."
        name, args = parse_tool_call_xml(text)
        assert name is None
        assert args is None

    def test_malformed_json(self):
        text = "<tool_call>this is not json</tool_call>"
        name, args = parse_tool_call_xml(text)
        assert name is None
        assert args is None

    def test_empty_tag(self):
        text = "<tool_call></tool_call>"
        name, args = parse_tool_call_xml(text)
        assert name is None
        assert args is None

    def test_missing_name_field(self):
        text = '<tool_call>{"arguments": {"x": 1}}</tool_call>'
        name, args = parse_tool_call_xml(text)
        assert name is None
        assert args is None

    def test_case_insensitive_tags(self):
        text = '<Tool_Call>{"name": "bash", "arguments": {}}</Tool_Call>'
        name, args = parse_tool_call_xml(text)
        assert name == "bash"
        assert args == {}

    def test_multiple_tool_calls_takes_last(self):
        text = (
            '<tool_call>{"name": "bash", "arguments": {"command": "pwd"}}</tool_call>\n'
            "That didn't work, let me try again.\n"
            '<tool_call>{"name": "bash", "arguments": {"command": "ls"}}</tool_call>'
        )
        name, args = parse_tool_call_xml(text)
        assert name == "bash"
        assert args == {"command": "ls"}

    def test_custom_tag_name(self):
        text = '<action>{"name": "move", "arguments": {"direction": "up"}}</action>'
        name, args = parse_tool_call_xml(text, tag="action")
        assert name == "move"
        assert args == {"direction": "up"}

    def test_nested_json_arguments(self):
        text = '<tool_call>{"name": "submit", "arguments": {"data": {"key": "value", "nested": [1, 2, 3]}}}</tool_call>'
        name, args = parse_tool_call_xml(text)
        assert name == "submit"
        assert args == {"data": {"key": "value", "nested": [1, 2, 3]}}


class TestParseToolCallJSON:
    """Tests for JSON-format tool call parsing."""

    def test_valid_json_tool_call(self):
        text = '{"name": "bash", "arguments": {"command": "ls"}}'
        name, args = parse_tool_call_json(text)
        assert name == "bash"
        assert args == {"command": "ls"}

    def test_json_with_surrounding_text(self):
        text = 'I will run this command: {"name": "bash", "arguments": {"command": "ls"}}'
        name, args = parse_tool_call_json(text)
        assert name == "bash"
        assert args == {"command": "ls"}

    def test_no_json_object(self):
        text = "This is just plain text without any JSON."
        name, args = parse_tool_call_json(text)
        assert name is None
        assert args is None

    def test_json_without_name(self):
        text = '{"arguments": {"x": 1}}'
        name, args = parse_tool_call_json(text)
        assert name is None
        assert args is None

    def test_malformed_json(self):
        text = '{"name": "bash", "arguments": {'
        name, args = parse_tool_call_json(text)
        assert name is None
        assert args is None

    def test_json_no_arguments_key(self):
        text = '{"name": "view"}'
        name, args = parse_tool_call_json(text)
        assert name == "view"
        assert args == {}

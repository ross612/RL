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

"""OpenReward environment adapter for NeMo RL.

Bridges OpenReward's session/tool API to NeMo RL's EnvironmentInterface,
enabling GRPO training against any hosted OpenReward environment.

Supports both single-turn (e.g. math QA) and multi-turn (e.g. CTF, code)
environments. Uses the standard step()-based pattern compatible with
NeMo RL's run_multi_turn_rollout().
"""

import asyncio
import json
import uuid
from typing import Any, NotRequired, TypedDict

import ray
import torch

from nemo_rl.data.interfaces import LLMMessageLogType
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.environments.interfaces import (
    EnvironmentInterface,
    EnvironmentReturn,
)


class OpenRewardConfig(TypedDict, total=False):
    """Configuration for OpenReward environment."""

    environment_name: str  # e.g. "GeneralReasoning/CTF"
    split: str  # e.g. "train"
    openreward_api_key: NotRequired[str | None]
    secrets: NotRequired[dict[str, str]]  # Secrets passed to OpenReward sessions
    tool_call_format: NotRequired[str]  # "xml" (default) or "json"
    tool_call_xml_tag: NotRequired[str]  # XML tag name, default "tool_call"
    max_concurrent_sessions: NotRequired[int]  # Default 64


class OpenRewardSessionMetadata(TypedDict):
    """Metadata carried across turns for a single sample.

    Stored in DatumSpec["extra_env_info"] and passed through
    EnvironmentReturn.metadata between turns.
    """

    session_id: str  # UUID linking to actor's internal session cache
    task_spec: dict[str, Any]  # Serializable task spec from OpenReward
    tool_names: list[str]  # Available tool names
    accumulated_reward: float  # Reward accumulated across turns
    turn_count: int  # Number of turns completed
    prompt_text: str  # Original prompt text (for lazy session creation)


def parse_tool_call_xml(text: str, tag: str = "tool_call") -> tuple[str | None, dict | None]:
    """Parse a tool call from XML-formatted model output.

    Expected format: <tool_call>{"name": "answer", "arguments": {"response": "42"}}</tool_call>

    Args:
        text: Model output text.
        tag: XML tag name to search for.

    Returns:
        Tuple of (tool_name, tool_arguments) or (None, None) if parsing fails.
    """
    open_tag = f"<{tag}>"
    close_tag = f"</{tag}>"

    text_lower = text.lower()
    start = text_lower.rfind(open_tag.lower())
    if start == -1:
        return None, None

    end = text_lower.find(close_tag.lower(), start + len(open_tag))
    if end == -1:
        # Close tag may be the stop string and was stripped - content goes to end
        content = text[start + len(open_tag) :].strip()
    else:
        content = text[start + len(open_tag) : end].strip()

    if not content:
        return None, None

    try:
        parsed = json.loads(content)
        tool_name = parsed.get("name")
        tool_args = parsed.get("arguments", {})
        if tool_name is None:
            return None, None
        return tool_name, tool_args
    except (json.JSONDecodeError, AttributeError):
        return None, None


def parse_tool_call_json(text: str) -> tuple[str | None, dict | None]:
    """Parse a tool call from JSON in model output.

    Searches for the last JSON object containing "name" and "arguments" keys.

    Args:
        text: Model output text.

    Returns:
        Tuple of (tool_name, tool_arguments) or (None, None) if parsing fails.
    """
    # Search backwards for the last JSON object
    last_brace = text.rfind("{")
    if last_brace == -1:
        return None, None

    # Try progressively larger substrings starting from last {
    for start in range(last_brace, -1, -1):
        if text[start] != "{":
            continue
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        parsed = json.loads(text[start : i + 1])
                        if "name" in parsed:
                            return parsed["name"], parsed.get("arguments", {})
                    except json.JSONDecodeError:
                        pass
                    break
    return None, None


@ray.remote(max_restarts=-1, max_task_retries=-1)
class OpenRewardEnvironment(EnvironmentInterface[OpenRewardSessionMetadata]):
    """OpenReward environment adapter for NeMo RL.

    Wraps an OpenReward hosted environment as a NeMo RL EnvironmentInterface.
    The model generates tool calls (formatted as XML or JSON), and this
    environment forwards them to the OpenReward session, returning tool
    results as observations for the next turn.

    Sessions are created lazily on the first step() call for each sample
    and cached internally by session_id. This avoids Ray serialization
    issues with HTTP session objects.
    """

    def __init__(self, cfg: OpenRewardConfig):
        self.cfg = cfg
        self.environment_name = cfg["environment_name"]
        self.split = cfg.get("split", "train")
        self.secrets = cfg.get("secrets", {})
        self.tool_call_format = cfg.get("tool_call_format", "xml")
        self.tool_call_xml_tag = cfg.get("tool_call_xml_tag", "tool_call")
        self.max_concurrent = cfg.get("max_concurrent_sessions", 64)

        # Import and initialize OpenReward client
        from openreward import AsyncOpenReward

        api_key = cfg.get("openreward_api_key")
        if api_key:
            self.or_client = AsyncOpenReward(api_key=api_key)
        else:
            self.or_client = AsyncOpenReward()

        self._environment = None  # Lazy-loaded
        self._tools_cache: list[dict] | None = None
        self._tool_names_cache: list[str] | None = None

        # Active sessions: maps session_id -> (session_object, context_manager)
        self._active_sessions: dict[str, Any] = {}
        self._session_cms: dict[str, Any] = {}

        # Semaphore for concurrency control
        self._semaphore = asyncio.Semaphore(self.max_concurrent)

    async def _get_environment(self):
        """Lazy-load the OpenReward environment handle."""
        if self._environment is None:
            self._environment = self.or_client.environments.get(name=self.environment_name)
        return self._environment

    async def _get_or_create_session(
        self, metadata: OpenRewardSessionMetadata
    ) -> Any:
        """Get an existing session or create one lazily.

        Sessions are created on first step() call and cached by session_id.
        """
        session_id = metadata["session_id"]
        if session_id in self._active_sessions:
            return self._active_sessions[session_id]

        environment = await self._get_environment()

        # Create a new session for this task
        cm = environment.session(
            task=metadata["task_spec"],
            secrets=self.secrets,
        )
        session = await cm.__aenter__()

        # Get prompt (discard - it was already embedded in the DatumSpec)
        await session.get_prompt()

        self._active_sessions[session_id] = session
        self._session_cms[session_id] = cm
        return session

    async def _cleanup_session(self, session_id: str) -> None:
        """Clean up a completed session."""
        if session_id in self._session_cms:
            try:
                await self._session_cms[session_id].__aexit__(None, None, None)
            except Exception:
                pass  # Best-effort cleanup
            del self._session_cms[session_id]
        self._active_sessions.pop(session_id, None)

    def _parse_tool_call(self, text: str) -> tuple[str | None, dict | None]:
        """Parse a tool call from model output based on configured format."""
        if self.tool_call_format == "xml":
            return parse_tool_call_xml(text, self.tool_call_xml_tag)
        elif self.tool_call_format == "json":
            return parse_tool_call_json(text)
        else:
            raise ValueError(f"Unknown tool_call_format: {self.tool_call_format}")

    async def _process_single_sample(
        self,
        message_log: LLMMessageLogType,
        metadata: OpenRewardSessionMetadata,
    ) -> tuple[
        dict[str, str],
        float,
        bool,
        list[str] | None,
        OpenRewardSessionMetadata | None,
        str | None,
    ]:
        """Process a single turn for one sample.

        Returns:
            Tuple of (observation, reward, terminated, next_stop_strings,
                      next_metadata, answer)
        """
        session_id = metadata["session_id"]
        tag = self.tool_call_xml_tag

        # Get the last assistant message content
        last_assistant_content = ""
        if message_log and message_log[-1]["role"] == "assistant":
            last_assistant_content = str(message_log[-1]["content"]).strip()

        # Parse tool call from model output
        tool_name, tool_args = self._parse_tool_call(last_assistant_content)

        if tool_name is None:
            # Model didn't produce a valid tool call - send error feedback
            available_tools = ", ".join(metadata["tool_names"])
            obs_content = (
                f"<environment>Invalid tool call. Please call one of: {available_tools}. "
                f"Format: <{tag}>{{\"name\": \"tool_name\", \"arguments\": {{...}}}}</{tag}>"
                f"</environment>\n"
            )
            next_metadata = dict(metadata)
            next_metadata["turn_count"] = metadata["turn_count"] + 1
            return (
                {"role": "environment", "content": obs_content},
                0.0,
                False,
                [f"</{tag}>"],
                next_metadata,
                None,
            )

        # Call the tool via the OpenReward session
        try:
            async with self._semaphore:
                session = await self._get_or_create_session(metadata)
                tool_result = await session.call_tool(tool_name, tool_args or {})

            reward = tool_result.reward if tool_result.reward is not None else 0.0
            finished = bool(tool_result.finished)

            # Build observation text from tool result
            if hasattr(tool_result, "blocks") and tool_result.blocks:
                obs_text = "\n".join(
                    block.text
                    for block in tool_result.blocks
                    if hasattr(block, "text")
                )
            else:
                obs_text = "Tool call completed."

            obs_content = f"<environment>{obs_text}</environment>\n"

            if finished:
                await self._cleanup_session(session_id)
                return (
                    {"role": "environment", "content": obs_content},
                    reward,
                    True,
                    None,
                    None,
                    None,
                )

            next_metadata = dict(metadata)
            next_metadata["accumulated_reward"] = metadata["accumulated_reward"] + reward
            next_metadata["turn_count"] = metadata["turn_count"] + 1
            return (
                {"role": "environment", "content": obs_content},
                reward,
                False,
                [f"</{tag}>"],
                next_metadata,
                None,
            )

        except Exception as e:
            # On error, terminate the episode with 0 reward
            await self._cleanup_session(session_id)
            return (
                {
                    "role": "environment",
                    "content": f"<environment>Error: {e}</environment>\n",
                },
                0.0,
                True,
                None,
                None,
                None,
            )

    def step(
        self,
        message_log_batch: list[LLMMessageLogType],
        metadata: list[OpenRewardSessionMetadata],
    ) -> EnvironmentReturn[OpenRewardSessionMetadata]:
        """Process a batch of OpenReward interactions.

        For each sample in the batch:
        1. Parse the model's tool call from the last assistant message
        2. Forward the tool call to the OpenReward session
        3. Return the tool result as the next observation

        Uses asyncio internally to handle concurrent HTTP calls.
        """
        loop = asyncio.new_event_loop()
        try:
            results = loop.run_until_complete(
                asyncio.gather(
                    *[
                        self._process_single_sample(msg_log, meta)
                        for msg_log, meta in zip(message_log_batch, metadata)
                    ]
                )
            )
        finally:
            loop.close()

        observations = []
        rewards = []
        terminateds = []
        all_stop_strings = []
        all_metadata = []
        all_answers = []

        for obs, rew, term, stops, next_meta, answer in results:
            observations.append(obs)
            rewards.append(rew)
            terminateds.append(term)
            all_stop_strings.append(stops)
            all_metadata.append(next_meta)
            all_answers.append(answer)

        return EnvironmentReturn(
            observations=observations,
            metadata=all_metadata,
            next_stop_strings=all_stop_strings,
            rewards=torch.tensor(rewards, dtype=torch.float32),
            terminateds=torch.tensor(terminateds, dtype=torch.bool),
            answers=all_answers,
        )

    def global_post_process_and_metrics(
        self, batch: BatchedDataDict
    ) -> tuple[BatchedDataDict, dict]:
        """Post-processing and metrics after all rollouts complete."""
        final_rewards = batch.get(
            "total_reward", torch.tensor([0.0] * len(batch["idx"]))
        )
        metrics = {}
        if len(final_rewards) > 0:
            metrics["openreward_mean_reward"] = final_rewards.mean().item()
            metrics["openreward_success_rate"] = (
                (final_rewards > 0).float().mean().item()
            )
            metrics["openreward_max_reward"] = final_rewards.max().item()
        return batch, metrics

    def shutdown(self) -> None:
        """Clean up all active sessions."""
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(
                asyncio.gather(
                    *[
                        self._cleanup_session(sid)
                        for sid in list(self._active_sessions.keys())
                    ]
                )
            )
        finally:
            loop.close()


# ========================================
# Helper functions for dataset creation
# ========================================


async def _fetch_tasks_and_tools(
    environment_name: str,
    split: str,
    openreward_api_key: str | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Fetch tasks and tool names from an OpenReward environment.

    Args:
        environment_name: The OpenReward environment name (e.g. "GeneralReasoning/CTF").
        split: The data split to fetch tasks from (e.g. "train", "test").
        openreward_api_key: Optional API key.

    Returns:
        Tuple of (task_info_list, tool_names).
    """
    from openreward import AsyncOpenReward

    client = AsyncOpenReward(api_key=openreward_api_key) if openreward_api_key else AsyncOpenReward()
    environment = client.environments.get(name=environment_name)
    tasks = await environment.list_tasks(split=split)
    tools = await environment.list_tools(format="openai")
    tool_names = [t["function"]["name"] for t in tools]

    task_info_list = []
    for i, task in enumerate(tasks):
        task_info_list.append(
            {
                "task_spec": task.task_spec if hasattr(task, "task_spec") else task,
                "task_id": getattr(task, "id", str(i)),
            }
        )

    return task_info_list, tool_names


def fetch_tasks_and_tools(
    environment_name: str,
    split: str,
    openreward_api_key: str | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Synchronous wrapper for _fetch_tasks_and_tools."""
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(
            _fetch_tasks_and_tools(environment_name, split, openreward_api_key)
        )
    finally:
        loop.close()


async def _fetch_prompt_for_task(
    environment_name: str,
    task_spec: dict[str, Any],
    secrets: dict[str, str],
    openreward_api_key: str | None = None,
) -> str:
    """Fetch the prompt for a single task by creating a temporary session.

    Args:
        environment_name: The OpenReward environment name.
        task_spec: The task specification dict.
        secrets: Secrets to pass to the session.
        openreward_api_key: Optional API key.

    Returns:
        The prompt text.
    """
    from openreward import AsyncOpenReward

    client = AsyncOpenReward(api_key=openreward_api_key) if openreward_api_key else AsyncOpenReward()
    environment = client.environments.get(name=environment_name)

    async with environment.session(task=task_spec, secrets=secrets) as session:
        prompt_blocks = await session.get_prompt()
        return "\n".join(
            block.text for block in prompt_blocks if hasattr(block, "text")
        )


def fetch_prompt_for_task(
    environment_name: str,
    task_spec: dict[str, Any],
    secrets: dict[str, str],
    openreward_api_key: str | None = None,
) -> str:
    """Synchronous wrapper for _fetch_prompt_for_task."""
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(
            _fetch_prompt_for_task(
                environment_name, task_spec, secrets, openreward_api_key
            )
        )
    finally:
        loop.close()


def generate_openreward_datum(
    tokenizer: Any,
    task_info: dict[str, Any],
    tool_names: list[str],
    prompt_text: str,
    task_name: str,
    idx: int,
    tool_call_xml_tag: str = "tool_call",
    add_system_prompt: bool = False,
) -> dict:
    """Generate a single DatumSpec for an OpenReward task.

    Args:
        tokenizer: The tokenizer to use.
        task_info: Dict with "task_spec" and "task_id" keys.
        tool_names: List of available tool names.
        prompt_text: The prompt text from OpenReward.
        task_name: The NeMo RL task name for env routing.
        idx: Sample index.
        tool_call_xml_tag: XML tag name for tool calls.
        add_system_prompt: Whether to add system prompt in chat template.

    Returns:
        A DatumSpec dict ready for the training loop.
    """
    from nemo_rl.data.interfaces import DatumSpec

    tag = tool_call_xml_tag
    tools_list = ", ".join(tool_names)

    # Append tool usage instructions to the prompt
    full_prompt = (
        f"{prompt_text}\n\n"
        f"You have the following tools available: {tools_list}\n"
        f"To call a tool, output:\n"
        f"<{tag}>{{\"name\": \"tool_name\", \"arguments\": {{...}}}}</{tag}>\n"
        f"Call exactly one tool at a time. Wait for the result before calling another."
    )

    initial_prompt_content = tokenizer.apply_chat_template(
        [{"role": "user", "content": full_prompt}],
        tokenize=False,
        add_generation_prompt=True,
        add_special_tokens=False,
    ).strip()

    tokenized_prompt = tokenizer(
        initial_prompt_content, return_tensors="pt", add_special_tokens=False
    )["input_ids"][0]

    message_log: LLMMessageLogType = [
        {
            "role": "user",
            "content": initial_prompt_content,
            "token_ids": tokenized_prompt,
        }
    ]

    session_id = str(uuid.uuid4())

    metadata = OpenRewardSessionMetadata(
        session_id=session_id,
        task_spec=task_info["task_spec"],
        tool_names=tool_names,
        accumulated_reward=0.0,
        turn_count=0,
        prompt_text=prompt_text,
    )

    stop_strings = [f"</{tag}>"]

    datum: DatumSpec = {
        "message_log": message_log,
        "length": len(tokenized_prompt),
        "extra_env_info": metadata,
        "loss_multiplier": 1.0,
        "idx": idx,
        "task_name": task_name,
        "stop_strings": stop_strings,
    }
    return datum

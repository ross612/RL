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

r"""Run GRPO training with OpenReward environments.

This script enables training against any hosted OpenReward environment.
It follows the same pattern as run_grpo_sliding_puzzle.py: a custom
IterableDataset fetches tasks from OpenReward, and the standard GRPO
multi-turn rollout loop handles generation + environment interaction.

Usage:
    python examples/run_grpo_openreward.py --config examples/configs/grpo_openreward.yaml

    # Override environment:
    python examples/run_grpo_openreward.py \
        --config examples/configs/grpo_openreward.yaml \
        ++env.openreward_env.environment_name="YourOrg/YourEnv"
"""

import argparse
import itertools
import os
import pprint
from typing import Any, Iterator

from omegaconf import OmegaConf
from torch.utils.data import IterableDataset

from nemo_rl.algorithms.grpo import MasterConfig, grpo_train, setup
from nemo_rl.algorithms.utils import get_tokenizer, set_seed
from nemo_rl.data.interfaces import DatumSpec
from nemo_rl.distributed.virtual_cluster import init_ray
from nemo_rl.environments.openreward_environment import (
    OpenRewardConfig,
    OpenRewardEnvironment,
    fetch_prompt_for_task,
    fetch_tasks_and_tools,
    generate_openreward_datum,
)
from nemo_rl.models.generation import configure_generation_config
from nemo_rl.utils.config import (
    load_config,
    parse_hydra_overrides,
    register_omegaconf_resolvers,
)
from nemo_rl.utils.logger import get_next_experiment_dir


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run GRPO training with OpenReward environments"
    )
    parser.add_argument(
        "--config", type=str, default=None, help="Path to YAML config file"
    )
    args, overrides = parser.parse_known_args()
    return args, overrides


class IterableOpenRewardDataset(IterableDataset):
    """An IterableDataset that generates OpenReward task datums indefinitely.

    On each iteration, picks a task from the pre-fetched task list, fetches
    its prompt from OpenReward, and yields a DatumSpec. Tasks are cycled
    through indefinitely.
    """

    def __init__(
        self,
        tokenizer: Any,
        tasks: list[dict[str, Any]],
        tool_names: list[str],
        environment_name: str,
        secrets: dict[str, str],
        task_name: str,
        tool_call_xml_tag: str,
        add_system_prompt: bool,
        length: int,
        openreward_api_key: str | None = None,
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.tasks = tasks
        self.tool_names = tool_names
        self.environment_name = environment_name
        self.secrets = secrets
        self.task_name = task_name
        self.tool_call_xml_tag = tool_call_xml_tag
        self.add_system_prompt = add_system_prompt
        self.length = length
        self.openreward_api_key = openreward_api_key

    def __iter__(self) -> Iterator[DatumSpec]:
        print(
            f"Starting IterableOpenRewardDataset "
            f"(environment={self.environment_name}, {len(self.tasks)} tasks)."
        )
        for idx, task_info in enumerate(itertools.cycle(self.tasks)):
            # Fetch prompt for this task from OpenReward
            prompt_text = fetch_prompt_for_task(
                environment_name=self.environment_name,
                task_spec=task_info["task_spec"],
                secrets=self.secrets,
                openreward_api_key=self.openreward_api_key,
            )

            yield generate_openreward_datum(
                tokenizer=self.tokenizer,
                task_info=task_info,
                tool_names=self.tool_names,
                prompt_text=prompt_text,
                task_name=self.task_name,
                idx=idx,
                tool_call_xml_tag=self.tool_call_xml_tag,
                add_system_prompt=self.add_system_prompt,
            )

    def __len__(self) -> int:
        return self.length


def setup_openreward_data(
    tokenizer: Any,
    env_cfg: dict[str, Any],
    task_name: str,
    length: int,
    val_length: int,
    add_system_prompt: bool,
) -> tuple[IterableDataset, IterableDataset | None, dict, dict]:
    """Set up OpenReward datasets and environment actor.

    Args:
        tokenizer: The tokenizer to use.
        env_cfg: The full env config section from YAML.
        task_name: The task name key in env_cfg.
        length: Length hint for training dataset.
        val_length: Length hint for validation dataset.
        add_system_prompt: Whether to add system prompt in chat template.

    Returns:
        Tuple of (train_dataset, val_dataset, task_to_env, val_task_to_env).
    """
    or_config = env_cfg[task_name]
    environment_name = or_config["environment_name"]
    split = or_config.get("split", "train")
    val_split = or_config.get("val_split", "test")
    openreward_api_key = or_config.get("openreward_api_key")
    secrets = or_config.get("secrets", {})
    tool_call_xml_tag = or_config.get("tool_call_xml_tag", "tool_call")

    # Fetch tasks and tools from OpenReward
    print(
        f"\n▶ Fetching tasks from OpenReward environment "
        f"'{environment_name}' (split={split})..."
    )
    train_tasks, tool_names = fetch_tasks_and_tools(
        environment_name, split, openreward_api_key
    )
    print(
        f"  Found {len(train_tasks)} training tasks "
        f"with {len(tool_names)} tools: {tool_names}"
    )

    # Create environment Ray actor
    actor_config = OpenRewardConfig(
        environment_name=environment_name,
        split=split,
        openreward_api_key=openreward_api_key,
        secrets=secrets,
        tool_call_format="xml",
        tool_call_xml_tag=tool_call_xml_tag,
        max_concurrent_sessions=or_config.get("max_concurrent_sessions", 64),
    )
    print("\n▶ Creating OpenReward environment actor...")
    env = OpenRewardEnvironment.options(num_gpus=0).remote(cfg=actor_config)
    task_to_env = {task_name: env}
    print(f"  Environment '{task_name}' created.")

    # Create training dataset
    print("\n▶ Setting up OpenReward datasets...")
    training_dataset = IterableOpenRewardDataset(
        tokenizer=tokenizer,
        tasks=train_tasks,
        tool_names=tool_names,
        environment_name=environment_name,
        secrets=secrets,
        task_name=task_name,
        tool_call_xml_tag=tool_call_xml_tag,
        add_system_prompt=add_system_prompt,
        length=length,
        openreward_api_key=openreward_api_key,
    )

    # Create validation dataset (use val_split if available, fall back to first few train tasks)
    val_dataset = None
    try:
        val_tasks, _ = fetch_tasks_and_tools(
            environment_name, val_split, openreward_api_key
        )
        print(f"  Found {len(val_tasks)} validation tasks (split={val_split})")
    except Exception as e:
        print(f"  Could not fetch validation split '{val_split}': {e}")
        print(f"  Using first {min(10, len(train_tasks))} training tasks for validation.")
        val_tasks = train_tasks[: min(10, len(train_tasks))]

    if val_tasks:
        val_dataset = IterableOpenRewardDataset(
            tokenizer=tokenizer,
            tasks=val_tasks,
            tool_names=tool_names,
            environment_name=environment_name,
            secrets=secrets,
            task_name=task_name,
            tool_call_xml_tag=tool_call_xml_tag,
            add_system_prompt=add_system_prompt,
            length=val_length,
            openreward_api_key=openreward_api_key,
        )

    val_task_to_env = task_to_env
    print("  ✓ Datasets ready.")
    return training_dataset, val_dataset, task_to_env, val_task_to_env


def main():
    """Main entry point."""
    register_omegaconf_resolvers()
    args, overrides = parse_args()

    if not args.config:
        args.config = os.path.join(
            os.path.dirname(__file__), "configs", "grpo_openreward.yaml"
        )

    config = load_config(args.config)
    print(f"Loaded configuration from: {args.config}")

    if overrides:
        print(f"Overrides: {overrides}")
        config = parse_hydra_overrides(config, overrides)

    config: MasterConfig = OmegaConf.to_container(config, resolve=True)
    print("Applied CLI overrides")

    # Set up logging directory
    config["logger"]["log_dir"] = get_next_experiment_dir(config["logger"]["log_dir"])
    print(f"Using log directory: {config['logger']['log_dir']}")
    if config["checkpointing"]["enabled"]:
        print(f"Using checkpoint directory: {config['checkpointing']['checkpoint_dir']}")

    print("\nFinal config:")
    pprint.pprint(config)

    init_ray()
    set_seed(config["grpo"]["seed"])

    # Setup tokenizer
    tokenizer = get_tokenizer(config["policy"]["tokenizer"])
    config["policy"]["generation"] = configure_generation_config(
        config["policy"]["generation"], tokenizer
    )

    # Determine the OpenReward task name from config
    or_task_name = list(config["env"].keys())[0]

    ds_length = (
        config["grpo"]["num_prompts_per_step"]
        * config["grpo"]["num_generations_per_prompt"]
        * config["grpo"]["max_num_steps"]
    )

    dataset, val_dataset, task_to_env, val_task_to_env = setup_openreward_data(
        tokenizer=tokenizer,
        env_cfg=config["env"],
        task_name=or_task_name,
        length=ds_length,
        val_length=config["grpo"]["max_val_samples"],
        add_system_prompt=config["data"].get("add_system_prompt", False),
    )

    (
        policy,
        policy_generation,
        cluster,
        dataloader,
        val_dataloader,
        loss_fn,
        logger,
        checkpointer,
        grpo_state,
        master_config,
    ) = setup(config, tokenizer, dataset, val_dataset)

    grpo_train(
        policy,
        policy_generation,
        dataloader,
        val_dataloader,
        tokenizer,
        loss_fn,
        task_to_env,
        val_task_to_env,
        logger,
        checkpointer,
        grpo_state,
        master_config,
    )


if __name__ == "__main__":
    main()

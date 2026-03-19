# Training with OpenReward Environments

This guide explains how to use NeMo RL's GRPO training with [OpenReward](https://openreward.ai/) hosted environments.

## Overview

[OpenReward](https://docs.openreward.ai/) is a platform for hosting AI agent environments built on the Open Reward Standard (ORS). It provides hosted environments with tasks, tools, and reward signals that agents interact with via function calling.

The NeMo RL integration lets you run GRPO training against any OpenReward environment using the standard multi-turn rollout loop. The model generates tool calls, which are forwarded to the OpenReward session, and rewards/observations flow back into the training loop.

### How It Works

```
1. Dataset fetches tasks + prompts from OpenReward
2. vLLM generates model response (stops at </tool_call>)
3. Environment parses tool call, forwards to OpenReward session
4. OpenReward returns reward + observation
5. If not finished, observation is appended and model generates again
6. Rewards flow into GRPO advantage estimation and loss computation
```

## Prerequisites

1. Install the OpenReward SDK:
   ```bash
   pip install openreward
   # Or with uv:
   uv pip install openreward
   ```

2. Get an API key from [openreward.ai/keys](https://openreward.ai/keys) and set it:
   ```bash
   export OPENREWARD_API_KEY=your-key
   ```

3. Ensure NeMo RL is set up following the main [Getting Started guide](../getting-started.md).

## Quick Start

```bash
python examples/run_grpo_openreward.py \
  --config examples/configs/grpo_openreward.yaml \
  ++env.openreward_env.environment_name="YourOrg/YourEnv"
```

## Configuration

The config file `examples/configs/grpo_openreward.yaml` extends the standard GRPO config. The key section is `env`:

```yaml
env:
  openreward_env:
    environment_name: "GeneralReasoning/CTF"  # OpenReward environment name
    split: "train"                             # Task split for training
    val_split: "test"                          # Task split for validation
    openreward_api_key: null                   # API key (or use env var)
    secrets: {}                                # Secrets for environment sessions
    tool_call_format: "xml"                    # How model formats tool calls
    tool_call_xml_tag: "tool_call"             # XML tag name
    max_concurrent_sessions: 64                # Concurrency limit
```

### Single-Turn vs Multi-Turn

- **Single-turn** (e.g., math QA): Set `grpo.max_rollout_turns: 1`. The environment returns `finished=True` after one tool call.
- **Multi-turn** (e.g., CTF, coding): Set `grpo.max_rollout_turns` to a higher value (e.g., 20-50). The model iterates tool calls until the environment signals completion.

### Tool Call Format

The model outputs tool calls as XML tags:

```
<tool_call>{"name": "bash", "arguments": {"command": "ls -la"}}</tool_call>
```

Generation stops at `</tool_call>` (configured as a stop string). The environment parses this, calls the OpenReward session, and returns the result wrapped in `<environment>...</environment>` tags.

### Secrets

Some OpenReward environments require API keys (e.g., for LLM graders). Pass them via the `secrets` config:

```yaml
env:
  openreward_env:
    secrets:
      openai_api_key: "sk-..."
```

## Architecture Details

### Session Management

OpenReward sessions are stateful HTTP connections scoped to one episode. The `OpenRewardEnvironment` Ray actor manages sessions internally:

1. The dataset creates a `DatumSpec` with a UUID `session_id` and the `task_spec` in metadata
2. On the first `step()` call, the actor lazily creates an OpenReward session for that `session_id`
3. Subsequent turns reuse the cached session
4. Sessions are cleaned up when the episode terminates or on error

### Batching

The `step()` method processes batches using `asyncio.gather()` internally, running all OpenReward API calls concurrently. The `max_concurrent_sessions` config limits how many sessions can make simultaneous API calls.

### Reward Flow

- OpenReward returns rewards per tool call (`ToolOutput.reward`)
- These are accumulated by NeMo RL's rollout loop across turns
- Dense rewards (per-step) and sparse rewards (final only) are both supported
- The total reward per episode feeds into GRPO advantage estimation

## Customization

### Using Different Models

```bash
python examples/run_grpo_openreward.py \
  --config examples/configs/grpo_openreward.yaml \
  ++policy.model_name="meta-llama/Llama-3.1-8B-Instruct" \
  ++policy.max_total_sequence_length=8192
```

### Scaling

```bash
# More GPUs for generation
python examples/run_grpo_openreward.py \
  --config examples/configs/grpo_openreward.yaml \
  ++cluster.gpus_per_node=4 \
  ++policy.generation.vllm_cfg.tensor_parallel_size=2

# Larger batches
python examples/run_grpo_openreward.py \
  --config examples/configs/grpo_openreward.yaml \
  ++grpo.num_prompts_per_step=64 \
  ++grpo.num_generations_per_prompt=16
```

## Troubleshooting

- **"openreward not found"**: Install with `pip install openreward`
- **API key errors**: Ensure `OPENREWARD_API_KEY` is set
- **Session timeouts**: Increase `max_concurrent_sessions` or check network connectivity
- **No valid tool call parsed**: Check that `tool_call_xml_tag` matches what the model outputs. Try a more capable instruction-tuned model.
- **Validation split not found**: Some environments only have `train`. Set `val_split` to `train` or remove the validation config.

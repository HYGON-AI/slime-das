# Examples

- [Model launchers](models/) for Qwen, GLM, and DeepSeek.
- [GLM-5.3 Flash FP8](models/GLM53_FP8.md), including the online rollout example.
- [Shared utilities](utils/) for shared environment setup, Ray startup and shutdown, and node checks.
- [Multi-Agent RL](multi_agent/README.md) for the upstream example on one or two HCU nodes using the [default HCU image](../docs/docker_images/README.md).
- [Coding Agent RL](coding_agent_rl/README.md) for Qwen3.8-27B, MiMo, Codex and Claude Code with Sunabako sandboxes.

See the [HCU user guide](../docs/user_guide.md) for single-node and multi-node setup. Run its HCU commands from the repository root. For the [upstream examples](../3rdparty/slime/examples/), run upstream launch commands from the Slime checkout so their relative paths resolve.

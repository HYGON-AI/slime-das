# HCU CI for v0.4.0

Pushes run static checks and the package smoke test. Select the v0.4.0
branch in Actions to dispatch PR Test (HCU) and Upstream Core Tests (HCU).
These manual jobs use the isolated hygon-bw1100-4card pool, HCU_BASE_IMAGE
and CI_MODEL_PATH. They apply the HCU overrides to the pinned Slime checkout
before starting Ray. The image provides Megatron and the test datasets.

The smoke test runs one Qwen rollout and training step. The six core scenarios
cover fully asynchronous rollout, disaggregated and colocated PPO, checkpoint
round trips, extended checkpoint and optimizer compatibility, and streaming
partial rollout. Each job uploads its logs separately. Keep credentials and
private data out of the test fixtures and logs.

The hosted dependency job verifies the pinned straw-queue wheels for Python
3.10 and 3.12. Each HCU pod imports the matching wheel from an isolated job
directory before starting Ray. This keeps the image's PyTorch installation
intact and does not require PyPI access from the HCU pool.

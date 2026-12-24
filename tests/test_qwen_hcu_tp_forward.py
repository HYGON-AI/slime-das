"""TP4 forward checks. Run with torchrun --nproc-per-node=4 --master-addr=127.0.0.1."""

import os
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

from qwen_hcu_forward_checks import (
    FULL_QKV_PROJ,
    GDN_HEAD_DIM,
    GDN_IN_PROJ,
    GDN_V_HEADS,
    HIDDEN,
    bf16,
    check_forward,
    rmsnorm_linear_reference,
)

TP = 4
TOKENS = 512
pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def tp():
    if int(os.environ.get("WORLD_SIZE", "1")) != TP:
        pytest.skip("launch this file with torchrun --nproc-per-node=4 --master-addr=127.0.0.1")
    if not torch.cuda.is_available():
        pytest.fail("torchrun has no GPU devices")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    dist.init_process_group("nccl", timeout=timedelta(seconds=90))
    try:
        assert dist.get_world_size() == TP and dist.get_rank() == rank, "expected four local ranks"
        device = torch.device("cuda", rank)
        print(f"rank={rank} gpu={torch.cuda.get_device_name(device)} torch={torch.__version__} "
              f"hip={torch.version.hip} collective={torch.cuda.nccl.version()}", flush=True)
        yield rank, device
    finally:
        dist.destroy_process_group()


def transport_inputs(rank):
    # Small integers and their sums are exactly representable in BF16.
    positions = torch.arange(TOKENS * HIDDEN, dtype=torch.int32).reshape(TOKENS, HIDDEN)
    return (positions * (rank + 1) % 29 - 14 + rank).to(torch.bfloat16)


def test_tp4_sequence_parallel_all_gather(tp):
    rank, device = tp
    parts = [transport_inputs(i).chunk(TP)[i] for i in range(TP)]
    x = parts[rank].to(device)

    def forward():
        output = torch.empty((TOKENS, HIDDEN), device=device, dtype=torch.bfloat16)
        dist.all_gather_into_tensor(output, x)
        return output

    check_forward(f"tp4.all_gather/rank{rank}", forward, torch.cat(parts), relative_l2_limit=0)


def test_tp4_sequence_parallel_reduce_scatter(tp):
    rank, device = tp
    parts = [transport_inputs(i) for i in range(TP)]
    x = parts[rank].to(device)
    expected = torch.stack(parts).float().sum(dim=0).bfloat16().chunk(TP)[rank]

    def forward():
        output = torch.empty((TOKENS // TP, HIDDEN), device=device, dtype=torch.bfloat16)
        dist.reduce_scatter_tensor(output, x)
        return output

    check_forward(f"tp4.reduce_scatter/rank{rank}", forward, expected, relative_l2_limit=0)


@pytest.mark.parametrize("projection", [GDN_IN_PROJ, FULL_QKV_PROJ], ids=["gdn_in_proj", "full_attention_qkv"])
def test_tp4_te_rmsnorm_column_parallel(projection, tp):
    from transformer_engine.pytorch import LayerNormLinear

    rank, device = tp
    rng = torch.Generator().manual_seed(20261120)
    x = bf16(rng, (TOKENS, 1, HIDDEN), 0.5)
    gamma = bf16(rng, (HIDDEN,), 0.02)
    weights = torch.Generator().manual_seed(20261120 + rank)
    weight = bf16(weights, (projection, HIDDEN), 0.015)
    layer = LayerNormLinear(
        HIDDEN, TP * projection, eps=1e-6, bias=False, normalization="RMSNorm",
        zero_centered_gamma=True, params_dtype=torch.bfloat16, device=device,
        parallel_mode="column", tp_group=dist.group.WORLD, tp_size=TP, sequence_parallel=True,
    )
    with torch.no_grad():
        layer.layer_norm_weight.copy_(gamma)
        layer.weight.copy_(weight)
    x_shard = x.chunk(TP)[rank].contiguous().to(device).requires_grad_()
    check_forward(
        f"tp4.LayerNormLinear/{projection}/rank{rank}", lambda: layer(x_shard),
        rmsnorm_linear_reference(x, gamma, weight), relative_l2_limit=0.012, max_abs_limit=0.06,
    )


def test_tp4_te_gdn_out_proj_row_parallel(tp):
    from transformer_engine.pytorch import Linear

    rank, device = tp
    local_features = GDN_V_HEADS * GDN_HEAD_DIM
    x_parts, weight_parts = [], []
    for i in range(TP):
        rng = torch.Generator().manual_seed(20261120 + i)
        x_parts.append(bf16(rng, (TOKENS, 1, local_features), 0.5))
        weight_parts.append(bf16(rng, (HIDDEN, local_features), 0.015))
    layer = Linear(
        TP * local_features, HIDDEN, bias=False, params_dtype=torch.bfloat16, device=device,
        parallel_mode="row", tp_group=dist.group.WORLD, tp_size=TP, sequence_parallel=True,
    )
    with torch.no_grad():
        layer.weight.copy_(weight_parts[rank])
    x_shard = x_parts[rank].to(device).requires_grad_()
    partials = [
        torch.nn.functional.linear(x.chunk(TP)[rank].double(), weight.double()).bfloat16().double()
        for x, weight in zip(x_parts, weight_parts, strict=True)
    ]
    expected = torch.stack(partials).sum(0).bfloat16()
    check_forward(
        f"tp4.Linear/gdn_out_proj/rank{rank}", lambda: layer(x_shard),
        expected, relative_l2_limit=0.012, max_abs_limit=0.06,
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-q", "-s", str(Path(__file__).resolve())]))

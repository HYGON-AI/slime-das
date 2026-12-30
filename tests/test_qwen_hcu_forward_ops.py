"""Isolated BF16 forward checks for the Qwen3.8-27B HCU training path."""

import importlib.metadata
import platform

import pytest
import torch

from qwen_hcu_forward_checks import (
    FLASH_HEAD_DIM,
    FLASH_KV_HEADS,
    FLASH_Q_HEADS,
    FULL_QKV_PROJ,
    GDN_CONV_CHANNELS,
    GDN_CONV_WIDTH,
    GDN_HEAD_DIM,
    GDN_IN_PROJ,
    GDN_QK_HEADS,
    GDN_V_HEADS,
    HIDDEN,
    bf16,
    causal_conv_reference,
    check_forward,
    cu_seqlens,
    flash_attention_reference,
    gated_delta_reference,
    l2_norm_reference,
    rmsnorm_linear_reference,
)

pytestmark = pytest.mark.unit
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an HCU or NVIDIA GPU with native kernels")
# The archived four microbatches had padded lengths 512/1024. The offset cases
# additionally check a partial tile and state reset between packed sequences.
LENGTHS = [(512,), (1024,), (63, 65, 511, 513)]


@pytest.fixture(scope="module", autouse=True)
def cpu_reference_threads():
    original = torch.get_num_threads()
    torch.set_num_threads(min(4, original))
    yield
    torch.set_num_threads(original)


@pytest.fixture(scope="module")
def device():
    versions = {}
    for name in ("flash-linear-attention", "fla-core", "flash-attn", "transformer-engine", "triton"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "no distribution metadata"
    print(f"host={platform.node()} gpu={torch.cuda.get_device_name()} torch={torch.__version__} "
          f"hip={torch.version.hip} cuda={torch.version.cuda} packages={versions}", flush=True)
    return torch.device("cuda", torch.cuda.current_device())


@pytest.fixture
def rng():
    return torch.Generator().manual_seed(20261120)


def test_cpu_references_reset_state_at_packed_boundary():
    # The one-channel examples have closed-form answers and expose carry-over.
    x = torch.tensor([[[1.0], [2.0], [3.0]]])
    weight = torch.ones((1, 2))
    conv = causal_conv_reference(x, weight, (2, 1))
    torch.testing.assert_close(conv, torch.nn.functional.silu(torch.tensor([[[1.0], [3.0], [3.0]]]).double()))

    # With beta = 1/2 and no decay, the updates are 0.5, 0.75, then 0.5 after reset.
    qkv = torch.ones((1, 3, 1, 1))
    g = torch.zeros((1, 3, 1))
    result = gated_delta_reference(qkv, qkv, qkv, g, torch.full_like(g, 0.5), (2, 1))
    torch.testing.assert_close(result.flatten(), torch.tensor([0.5, 0.75, 0.5], dtype=torch.float64))

    # Unit queries/keys yield a prefix mean within each sequence.
    query = torch.ones((3, 2, 1))
    key = torch.ones((3, 1, 1))
    value = torch.tensor([[[10.0]], [[20.0]], [[30.0]]])
    full_attention = flash_attention_reference(query, key, value, (2, 1))
    torch.testing.assert_close(full_attention[:, 0, 0], torch.tensor([10, 15, 30], dtype=torch.float64))


def test_forward_checker_distinguishes_repeat_drift_from_reference_error(monkeypatch):
    monkeypatch.setenv("QWEN_FORWARD_REPEATS", "2")
    expected = torch.tensor([1.0], dtype=torch.bfloat16)
    probe_outputs = iter((expected, expected + 0.0078125))
    with pytest.raises(AssertionError, match="different output bytes"):
        check_forward("selftest", lambda: next(probe_outputs), expected, relative_l2_limit=0.01)
    with pytest.raises(AssertionError, match="CPU reference mismatch"):
        check_forward("selftest", lambda: expected + 1, expected, relative_l2_limit=0.01)


@gpu
@pytest.mark.parametrize("lengths", LENGTHS)
def test_fla_causal_conv1d_silu(lengths, device, rng):
    from fla.modules.convolution import causal_conv1d

    x = bf16(rng, (1, sum(lengths), GDN_CONV_CHANNELS), 0.5)
    weight = bf16(rng, (GDN_CONV_CHANNELS, GDN_CONV_WIDTH), 0.25)
    x_gpu, w_gpu = (tensor.to(device).requires_grad_() for tensor in (x, weight))
    packed = cu_seqlens(lengths, device)

    def forward(sequence, cu):
        y, _ = causal_conv1d(
            x=sequence, weight=w_gpu, bias=None, activation="silu",
            initial_state=None, output_final_state=False, cu_seqlens=cu,
        )
        return y

    check_forward(
        f"fla.causal_conv1d/{lengths}", lambda: forward(x_gpu, packed),
        causal_conv_reference(x, weight, lengths), relative_l2_limit=0.012, max_abs_limit=0.025,
        split_operation=(
            lambda: torch.cat([forward(part.contiguous(), None) for part in x_gpu.split(lengths, dim=1)], dim=1)
        ) if len(lengths) > 1 else None,
    )


@gpu
@pytest.mark.parametrize("tokens", [512, 1024])
def test_fla_qk_l2norm(tokens, device, rng):
    from fla.modules.l2norm import l2norm

    x = bf16(rng, (1, tokens, 2 * GDN_QK_HEADS, GDN_HEAD_DIM), 0.5)
    x_gpu = x.to(device).requires_grad_()
    check_forward(
        f"fla.l2norm/{tokens}", lambda: l2norm(x_gpu), l2_norm_reference(x),
        relative_l2_limit=0.004, max_abs_limit=0.002,
    )


@gpu
@pytest.mark.parametrize("lengths", LENGTHS)
def test_fla_chunk_gated_delta_rule(lengths, device, rng):
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    tokens = sum(lengths)
    q0, k0 = (bf16(rng, (1, tokens, GDN_QK_HEADS, GDN_HEAD_DIM)) for _ in range(2))
    repeat = GDN_V_HEADS // GDN_QK_HEADS
    q, k = (l2_norm_reference(x).bfloat16().repeat_interleave(repeat, dim=2).contiguous() for x in (q0, k0))
    v = bf16(rng, (1, tokens, GDN_V_HEADS, GDN_HEAD_DIM), 0.5)
    g = -torch.rand((1, tokens, GDN_V_HEADS), generator=rng) * 0.1
    beta = torch.rand(g.shape, generator=rng).bfloat16()
    inputs = [x.to(device).requires_grad_() for x in (q, k, v, g, beta)]
    packed = cu_seqlens(lengths, device)

    def forward(query, key, value, decay, update, cu):
        y, _ = chunk_gated_delta_rule(
            query, key, value, g=decay, beta=update, initial_state=None,
            output_final_state=False, use_qk_l2norm_in_kernel=False, cu_seqlens=cu,
        )
        return y

    def separate():
        per_input = [x.split(lengths, dim=1) for x in inputs]
        outputs = [forward(*(x.contiguous() for x in parts), None) for parts in zip(*per_input, strict=True)]
        return torch.cat(outputs, dim=1)

    check_forward(
        f"fla.chunk_gated_delta_rule/{lengths}", lambda: forward(*inputs, packed),
        gated_delta_reference(q, k, v, g, beta, lengths), relative_l2_limit=0.02, max_abs_limit=0.004,
        split_operation=separate if len(lengths) > 1 else None,
    )


@gpu
@pytest.mark.parametrize("lengths", LENGTHS)
def test_flash_attention_varlen_causal_gqa(lengths, device, rng):
    from flash_attn.flash_attn_interface import flash_attn_varlen_func

    tokens = sum(lengths)
    q = bf16(rng, (tokens, FLASH_Q_HEADS, FLASH_HEAD_DIM), 0.8)
    k, v = (bf16(rng, (tokens, FLASH_KV_HEADS, FLASH_HEAD_DIM), 0.8) for _ in range(2))
    inputs = [x.to(device).requires_grad_() for x in (q, k, v)]

    def forward(query, key, value, current_lengths):
        cu = cu_seqlens(current_lengths, device)
        return flash_attn_varlen_func(
            query, key, value, cu, cu, max(current_lengths), max(current_lengths),
            dropout_p=0.0, causal=True,
        )

    def separate():
        per_input = [x.split(lengths) for x in inputs]
        outputs = [forward(*parts, (n,)) for parts, n in zip(zip(*per_input, strict=True), lengths, strict=True)]
        return torch.cat(outputs)

    check_forward(
        f"flash_attn.varlen/{lengths}", lambda: forward(*inputs, lengths),
        flash_attention_reference(q, k, v, lengths), relative_l2_limit=0.008, max_abs_limit=0.025,
        split_operation=separate if len(lengths) > 1 else None,
    )


@gpu
@pytest.mark.parametrize("projection", [GDN_IN_PROJ, FULL_QKV_PROJ], ids=["gdn_in_proj", "full_attention_qkv"])
def test_te_rmsnorm_linear(projection, device, rng):
    from transformer_engine.pytorch import LayerNormLinear

    x = bf16(rng, (512, HIDDEN), 0.5)
    gamma = bf16(rng, (HIDDEN,), 0.02)
    weight = bf16(rng, (projection, HIDDEN), 0.015)
    layer = LayerNormLinear(
        HIDDEN, projection, eps=1e-6, bias=False, normalization="RMSNorm",
        zero_centered_gamma=True, params_dtype=torch.bfloat16, device=device,
    )
    with torch.no_grad():
        layer.layer_norm_weight.copy_(gamma)
        layer.weight.copy_(weight)
    x_gpu = x.to(device).requires_grad_()
    # Keep autograd enabled for the forward, as in training.
    check_forward(
        f"transformer_engine.LayerNormLinear/{projection}", lambda: layer(x_gpu),
        rmsnorm_linear_reference(x, gamma, weight), relative_l2_limit=0.012, max_abs_limit=0.06,
    )


@gpu
def test_te_gdn_out_proj(device, rng):
    from transformer_engine.pytorch import Linear

    local_features = GDN_V_HEADS * GDN_HEAD_DIM
    x = bf16(rng, (512, 1, local_features), 0.5)
    weight = bf16(rng, (HIDDEN, local_features), 0.015)
    layer = Linear(local_features, HIDDEN, bias=False, params_dtype=torch.bfloat16, device=device)
    with torch.no_grad():
        layer.weight.copy_(weight)
    x_gpu = x.to(device).requires_grad_()
    check_forward(
        "transformer_engine.Linear/gdn_out_proj", lambda: layer(x_gpu),
        torch.nn.functional.linear(x.double(), weight.double()), relative_l2_limit=0.008, max_abs_limit=0.03,
    )

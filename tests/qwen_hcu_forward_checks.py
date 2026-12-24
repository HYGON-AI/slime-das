"""Inputs and CPU references for Qwen3.8-27B forward diagnostics."""

import hashlib
import json
import math
import os

import torch
import torch.nn.functional as F


# Per-rank dimensions from the TP4 Qwen3.8-27B training configuration.
HIDDEN = 5120
GDN_QK_HEADS = 4
GDN_V_HEADS = 12
GDN_HEAD_DIM = 128
FLASH_Q_HEADS = 6
FLASH_KV_HEADS = 1
FLASH_HEAD_DIM = 256
GDN_CONV_WIDTH = 4
GDN_CONV_CHANNELS = (2 * GDN_QK_HEADS + GDN_V_HEADS) * GDN_HEAD_DIM
GDN_IN_PROJ = GDN_CONV_CHANNELS + GDN_V_HEADS * (GDN_HEAD_DIM + 2)
FULL_QKV_PROJ = (2 * FLASH_Q_HEADS + 2 * FLASH_KV_HEADS) * FLASH_HEAD_DIM


def bf16(generator, shape, scale=1.0):
    """Generate on CPU so all devices receive the same rounded BF16 inputs."""
    return (torch.randn(shape, generator=generator) * scale).to(torch.bfloat16)


def offsets(lengths):
    return [0, *torch.tensor(lengths, dtype=torch.int64).cumsum(0).tolist()]


def cu_seqlens(lengths, device):
    return torch.tensor(offsets(lengths), dtype=torch.int32, device=device)


def causal_conv_reference(x, weight, lengths):
    width = weight.shape[-1]
    output = []
    for sequence in x.double().split(lengths, dim=1):
        # Unfold explicitly so the reference does not use the GPU convolution backend.
        windows = F.pad(sequence.transpose(1, 2), (width - 1, 0)).unfold(-1, width, 1)
        conv = (windows * weight.double()[None, :, None, :]).sum(-1)
        output.append(F.silu(conv.transpose(1, 2)))
    return torch.cat(output, dim=1)


def l2_norm_reference(x, eps=1e-6):
    x = x.double()
    return x * (x.square().sum(-1, keepdim=True) + eps).rsqrt()


def gated_delta_reference(q, k, v, g, beta, lengths):
    q, k, v, g, beta = (tensor[0].double() for tensor in (q, k, v, g, beta))
    output = torch.empty_like(v)
    boundaries = offsets(lengths)
    for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
        state = torch.zeros((v.size(1), q.size(2), v.size(2)), dtype=torch.float64)
        for t in range(start, end):
            state.mul_(g[t].exp()[:, None, None])
            prediction = (state * k[t, :, :, None]).sum(-2)
            correction = (v[t] - prediction) * beta[t, :, None]
            state.add_(k[t, :, :, None] * correction[:, None, :])
            output[t] = (state * q[t, :, :, None]).sum(-2) / math.sqrt(q.size(-1))
    return output.unsqueeze(0)


def flash_attention_reference(q, k, v, lengths):
    output = []
    for qs, ks, vs in zip(q.split(lengths), k.split(lengths), v.split(lengths), strict=True):
        repeat = qs.size(1) // ks.size(1)
        qs = qs.transpose(0, 1).double()
        ks = ks.repeat_interleave(repeat, dim=1).transpose(0, 1).double()
        vs = vs.repeat_interleave(repeat, dim=1).transpose(0, 1).double()
        scores = (qs @ ks.transpose(-1, -2)) / math.sqrt(qs.size(-1))
        mask = torch.ones(scores.shape[-2:], dtype=torch.bool).triu(diagonal=1)
        output.append((scores.masked_fill(mask, -torch.inf).softmax(-1) @ vs).transpose(0, 1))
    return torch.cat(output)


def rmsnorm_linear_reference(x, gamma, weight, eps=1e-6):
    x = x.double()
    normalized = x * (x.square().mean(-1, keepdim=True) + eps).rsqrt() * (1 + gamma.double())
    # TE rounds the RMSNorm result to the GEMM input dtype.
    return F.linear(normalized.to(gamma.dtype).double(), weight.double()).to(gamma.dtype)


def snapshot(tensor):
    # The GPU-to-CPU copy also makes asynchronous kernel failures surface here.
    return tensor.detach().cpu().contiguous().clone()


def byte_view(tensor):
    return tensor.contiguous().reshape(-1).view(torch.uint8)


def error(actual, reference):
    assert actual.shape == reference.shape, (actual.shape, reference.shape)
    actual, reference = actual.double(), reference.double()
    if not bool(torch.isfinite(actual).all() and torch.isfinite(reference).all()):
        return {"max_abs": math.inf, "relative_l2": math.inf}
    difference = actual - reference
    denominator = torch.linalg.vector_norm(reference).item()
    magnitude = torch.linalg.vector_norm(difference).item()
    return {
        "max_abs": difference.abs().max().item(),
        "relative_l2": magnitude / denominator if denominator else (math.inf if magnitude else 0.0),
    }


def check_forward(name, operation, reference, *, relative_l2_limit, max_abs_limit=None, split_operation=None):
    repeats = int(os.environ.get("QWEN_FORWARD_REPEATS", "8"))
    if repeats < 2:
        raise ValueError("QWEN_FORWARD_REPEATS must be at least 2")

    # Keep outputs alive and defer host reads until all launches are queued.
    outputs = [operation().detach() for _ in range(repeats)]
    first = snapshot(outputs[0])
    worst = {"max_abs": 0.0, "relative_l2": 0.0}
    changed = []
    for trial, output in enumerate(outputs[1:], start=1):
        output = snapshot(output)
        if not torch.equal(byte_view(first), byte_view(output)):
            changed.append(trial)
            worst = {key: max(worst[key], value) for key, value in error(output, first).items()}

    reference_error = error(first, reference)
    split_error = error(first, snapshot(split_operation())) if split_operation is not None else None
    report = {
        "case": name,
        "shape": list(first.shape),
        "dtype": str(first.dtype),
        "sha256": hashlib.sha256(byte_view(first).numpy()).hexdigest(),
        "repeats": repeats,
        "changed_trials": changed,
        "worst_repeat_error": worst,
        "reference_error": reference_error,
        "packed_vs_separate_error": split_error,
        "limits": {"relative_l2": relative_l2_limit, "max_abs": max_abs_limit},
    }
    message = json.dumps(report)
    print(message, flush=True)
    assert not changed, f"Identical inputs produced different output bytes: {message}"
    for scenario, observed in (("CPU reference", reference_error), ("Packed boundary", split_error)):
        if observed is None:
            continue
        assert observed["relative_l2"] <= relative_l2_limit, f"{scenario} mismatch: {message}"
        if max_abs_limit is not None:
            assert observed["max_abs"] <= max_abs_limit, f"{scenario} peak error: {message}"

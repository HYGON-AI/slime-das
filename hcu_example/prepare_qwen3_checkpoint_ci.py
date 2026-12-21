# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import argparse
import shlex
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM


def main():
    parser = argparse.ArgumentParser(description="Create a small Qwen3 model for HCU checkpoint roundtrips.")
    parser.add_argument("source", type=Path, help="Local Qwen3 model directory used for the tokenizer")
    parser.add_argument("output", type=Path, help="Job-local directory for the model and Megatron arguments")
    args = parser.parse_args()

    source_config = AutoConfig.from_pretrained(args.source, local_files_only=True)
    if source_config.model_type != "qwen3":
        parser.error(f"Expected a Qwen3 model at {args.source}, got {source_config.model_type}")
    tokenizer = AutoTokenizer.from_pretrained(args.source, local_files_only=True)
    rotary_base = 1_000_000
    config = Qwen3Config(
        vocab_size=source_config.vocab_size,
        hidden_size=512,
        intermediate_size=1536,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=128,
        max_position_embeddings=4096,
        rms_norm_eps=1e-6,
        rope_theta=rotary_base,
        tie_word_embeddings=source_config.tie_word_embeddings,
        bos_token_id=source_config.bos_token_id,
        eos_token_id=source_config.eos_token_id,
        pad_token_id=source_config.pad_token_id,
    )

    torch.manual_seed(0)
    model = Qwen3ForCausalLM(config).to(dtype=torch.bfloat16)
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)

    model_args = [
        "--swiglu",
        "--group-query-attention",
        "--use-rotary-position-embeddings",
        "--disable-bias-linear",
        "--qk-layernorm",
    ]
    for option, value in {
        "--num-layers": config.num_hidden_layers,
        "--hidden-size": config.hidden_size,
        "--ffn-hidden-size": config.intermediate_size,
        "--num-attention-heads": config.num_attention_heads,
        "--num-query-groups": config.num_key_value_heads,
        "--rotary-base": rotary_base,
        "--normalization": "RMSNorm",
        "--norm-epsilon": config.rms_norm_eps,
        "--vocab-size": config.vocab_size,
        "--kv-channels": config.head_dim,
    }.items():
        model_args.extend((option, str(value)))
    if not config.tie_word_embeddings:
        model_args.append("--untie-embeddings-and-output-weights")
    (args.output / "model-args.sh").write_text(f"MODEL_ARGS=({shlex.join(model_args)})\n", encoding="utf-8")
    print(f"Prepared Qwen3 checkpoint model with {model.num_parameters():,} parameters at {args.output}")


if __name__ == "__main__":
    main()

from hcu_slime.bridge.config import patch_auto_bridge_hf_config


def get_bridge_provider(args, role):
    from megatron.bridge import AutoBridge
    from slime.backends.megatron_utils.model_provider import LinearForLastLayer

    import hcu_slime.bridge.glm4v_moe  # noqa: F401  # register custom bridges

    bridge = patch_auto_bridge_hf_config(AutoBridge.from_hf_pretrained(args.hf_checkpoint, trust_remote_code=True))
    provider = bridge.to_megatron_provider(load_weights=False)
    # TODO: we should not manually set this...
    provider.tensor_model_parallel_size = args.tensor_model_parallel_size
    provider.pipeline_model_parallel_size = args.pipeline_model_parallel_size
    provider.expert_model_parallel_size = args.expert_model_parallel_size
    provider.expert_tensor_parallel_size = args.expert_tensor_parallel_size
    provider.sequence_parallel = args.sequence_parallel
    provider.context_parallel_size = args.context_parallel_size
    provider.variable_seq_lengths = args.variable_seq_lengths
    provider.gradient_accumulation_fusion = getattr(args, "gradient_accumulation_fusion", False)
    if hasattr(args, "moe_token_dispatcher_type"):
        provider.moe_token_dispatcher_type = args.moe_token_dispatcher_type
    if getattr(args, "decoder_first_pipeline_num_layers", None) is not None:
        provider.num_layers_in_first_pipeline_stage = args.decoder_first_pipeline_num_layers
    if getattr(args, "decoder_last_pipeline_num_layers", None) is not None:
        provider.num_layers_in_last_pipeline_stage = args.decoder_last_pipeline_num_layers

    requested_dsa_backend = getattr(args, "dsa_kernel_backend", None)
    if requested_dsa_backend is not None:
        if not hasattr(provider, "dsa_kernel_backend"):
            raise RuntimeError(
                f"{type(provider).__name__} does not expose dsa_kernel_backend"
            )
        provider.dsa_kernel_backend = requested_dsa_backend
    provider.finalize()

    if role == "critic":
        _original_provide = provider.provide

        def _critic_provide(pre_process=True, post_process=True, vp_stage=None):
            model = _original_provide(pre_process=pre_process, post_process=post_process, vp_stage=vp_stage)
            if post_process:
                model.output_layer = LinearForLastLayer(
                    input_size=model.config.hidden_size, output_size=1, config=model.config
                )
            return model

        return _critic_provide

    return provider.provide

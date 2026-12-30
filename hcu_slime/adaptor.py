import logging
import os
import sys

GLM_DSA_SPEC = ("slime_plugins.models.glm5.glm5", "get_glm5_spec")


def _exclude_ray_worker_fields():
    # Legacy HCU adapters promote unknown CLI tokens to TransformerConfig
    # fields. Ray starts workers with --name=value arguments, including
    # --node-ip-address=..., which are not valid dataclass field names.
    argv = sys.argv[1:]
    if not any(arg.startswith("--node-ip-address=") for arg in argv):
        return
    module = sys.modules.get("hcu_megatron.training.arguments")
    if not hasattr(module, "parser_unknown_args"):
        return
    fields = vars(module.get_adaptor_args())
    for arg in argv:
        if arg.startswith("--") and "=" in arg:
            fields.pop(arg[2:].replace("-", "_"), None)


def load_megatron_adaptor():
    adapter = os.getenv("HCU_SLIME_MEGATRON_ADAPTER")
    if adapter == "none":
        return
    if adapter == "bridge":
        from pkgutil import extend_path

        import hcu_megatron

        # Megatron-LM-das now ships a regular package. Bridge contributes
        # hcu_megatron.bridge from its own src directory on PYTHONPATH.
        hcu_megatron.__path__ = extend_path(hcu_megatron.__path__, hcu_megatron.__name__)
        from hcu_megatron_bridge import megatron_adaptor

        return
    try:
        from hcu_megatron import megatron_adaptor

        _exclude_ray_worker_fields()
    except ModuleNotFoundError as error:
        if error.name != "hcu_megatron":
            raise
        logging.getLogger(__name__).info("hcu_megatron is not installed. GLM5 cannot run.")


def add_glm_hip_dsa_argument(parser):
    # Megatron registers this option before invoking Slime's argument provider.
    for action in parser._actions:
        if "--dsa-kernel-backend" in action.option_strings:
            if action.choices is not None and "hip" not in action.choices:
                action.choices = (*action.choices, "hip")
            break
    return parser


def select_glm_hip_dsa(args):
    if getattr(args, "dsa_kernel_backend", None) != "hip":
        return
    if tuple(getattr(args, "spec", None) or ()) != GLM_DSA_SPEC:
        raise ValueError("--dsa-kernel-backend hip requires the Slime GLM-5 or GLM-5.2 model spec.")
    if args.context_parallel_size != 1:
        raise ValueError("--dsa-kernel-backend hip requires --context-parallel-size 1.")
    # The Slime model spec owns the HIP kernels. Keep the Megatron Core
    # config on a backend it supports when the training actor constructs it.
    args.hcu_glm_hip_dsa = True
    args.dsa_kernel_backend = "none"

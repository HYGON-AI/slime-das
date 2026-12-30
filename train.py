"""Run the pinned upstream driver with the HCU Megatron adapter loaded."""

from pathlib import Path
from runpy import run_path

from hcu_slime.adaptor import add_glm_hip_dsa_argument, load_megatron_adaptor, select_glm_hip_dsa

load_megatron_adaptor()
_driver = run_path(str(Path(__file__).resolve().parent / "3rdparty/slime/train.py"))
train = _driver["train"]
main = _driver["main"]
configure_logger = _driver["configure_logger"]


def parse_args(add_custom_arguments=None, *, return_restore_plan=False):
    def add_arguments(parser):
        parser = add_glm_hip_dsa_argument(parser)
        return add_custom_arguments(parser) if add_custom_arguments is not None else parser

    result = _driver["parse_args"](add_arguments, return_restore_plan=return_restore_plan)
    args = result[0] if return_restore_plan else result
    select_glm_hip_dsa(args)
    return result


if __name__ == "__main__":
    args, restore_plan = parse_args(return_restore_plan=True)
    configure_logger()
    main(args, restore_plan)

"""Compatibility entry point for the v0.4.0 unified training driver.

Select fully asynchronous rollout explicitly with --rollout-function-path.
"""

import sys

from train import configure_logger, main, parse_args


if __name__ == "__main__":
    print(
        "train_async.py is a compatibility entry point; use train.py. "
        "For fully asynchronous rollout, set --rollout-function-path "
        "slime.rollout.fully_async_rollout.generate_rollout_fully_async.",
        file=sys.stderr,
        flush=True,
    )
    args, restore_plan = parse_args(return_restore_plan=True)
    configure_logger()
    main(args, restore_plan)

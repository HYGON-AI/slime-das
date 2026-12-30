# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Activate the 0.5.22 HCU adapter only for local SGLang engines."""

import os


def hcu_plugin_enabled(env):
    plugins = env.get("SGLANG_PLUGINS", os.environ.get("SGLANG_PLUGINS", ""))
    return "hcu" in (name.strip() for name in plugins.split(","))


def configure_engine_env(env):
    # Ray workers and multiprocessing.spawn do not run via `sglang serve`.
    # sitecustomize must see the host before either interpreter imports torch.
    if hcu_plugin_enabled(env):
        env.setdefault("SGLANG_PLUGINS", os.environ.get("SGLANG_PLUGINS", ""))
        env["HCU_ADAPTER_HOST"] = "sglang"


def run_server(server_args):
    if hcu_plugin_enabled(os.environ):
        if os.environ.get("_HCU_ADAPTER_ACTIVE_HOST") != "sglang":
            raise RuntimeError("HCU adapter inactive. Set HCU_ADAPTER_HOST=sglang before starting the engine.")

        from sglang.srt.plugins import load_plugins

        # Follow the 0.5.22 CLI order. run_server resolves and seals ServerArgs
        # before dispatching to the HTTP or encoder server.
        load_plugins()
        from sglang.launch_server import run_server as launch_server
    else:
        # The 0.5.18 HCU fork has its own built-in backend.
        from sglang.srt.entrypoints.http_server import launch_server

    launch_server(server_args)

#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

# shellcheck source=3rdparty/slime/scripts/models/deepseek-v3.sh
MODEL_ARGS_NUM_LAYERS=3 source "$(dirname -- "${BASH_SOURCE[0]}")/../../3rdparty/slime/scripts/models/deepseek-v3.sh"

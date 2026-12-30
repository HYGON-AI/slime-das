#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

exec bash "$(dirname -- "${BASH_SOURCE[0]}")/utils/start_ray.sh" "$@"

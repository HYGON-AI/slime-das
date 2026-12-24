"""Regression tests for legacy HCU argument parsing in a Ray actor."""

import sys
import unittest
from dataclasses import make_dataclass
from types import SimpleNamespace
from unittest.mock import patch

from hcu_slime.adaptor import _exclude_ray_worker_fields


class RayAdaptorArgsTest(unittest.TestCase):
    def test_only_removes_synthetic_worker_fields(self):
        argv = ["default_worker.py", "--node-ip-address=127.0.0.1", "--worker-id=abc-123"]
        fields = SimpleNamespace(seed=42, node_ip_address="preserve")
        for arg in argv[1:]:
            setattr(fields, arg[2:].replace("-", "_"), True)
        module = SimpleNamespace(parser_unknown_args=True, get_adaptor_args=lambda: fields)
        with patch.dict(sys.modules, {"hcu_megatron.training.arguments": module}), patch.object(sys, "argv", argv):
            with self.assertRaises(TypeError):
                make_dataclass("Before", list(vars(fields)))
            _exclude_ray_worker_fields()
            _exclude_ray_worker_fields()
            config = make_dataclass("After", list(vars(fields)))(**vars(fields))
            self.assertEqual(vars(config), {"seed": 42, "node_ip_address": "preserve"})
            self.assertIs(sys.argv, argv)

    def test_driver_and_new_adapters_are_untouched(self):
        module = SimpleNamespace(parser_unknown_args=True)
        with patch.dict(sys.modules, {"hcu_megatron.training.arguments": module}):
            with patch.object(sys, "argv", ["train.py", "--seed=42"]):
                _exclude_ray_worker_fields()
            del module.parser_unknown_args
            with patch.object(sys, "argv", ["default_worker.py", "--node-ip-address=127.0.0.1"]):
                _exclude_ray_worker_fields()

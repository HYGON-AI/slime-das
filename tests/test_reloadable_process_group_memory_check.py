from __future__ import annotations

import pytest

from slime.utils import memory_utils
from slime.utils import reloadable_process_group as rpg

NUM_GPUS = 0


@pytest.mark.unit
def test_selected_comm_ops_skip_memory_check():
    skipped_ops = {
        "all_gather_into_tensor",
        "allgather_into_tensor_coalesced",
        "barrier",
        "broadcast_object_list",
        "reduce_scatter_tensor",
        "all_to_all_single",
        "isend",
        "irecv",
    }
    checked_ops = {
        "all_reduce",
        "all_gather",
        "broadcast",
        "reduce_scatter",
        "all_to_all",
        "send",
        "recv",
        "reduce_scatter_tensor_coalesced",
    }

    for op_name in skipped_ops:
        assert not rpg._should_check_memory_for_comm(op_name)

    for op_name in checked_ops:
        assert rpg._should_check_memory_for_comm(op_name)


@pytest.mark.unit
def test_wrap_low_level_call_can_skip_memory_check(monkeypatch):
    monkeypatch.setattr(rpg, "free_device_memory_gib", lambda: pytest.fail("unexpected memory check"))
    with rpg._wrap_low_level_call(check_memory=False):
        pass


@pytest.mark.unit
@pytest.mark.parametrize("free_mib, should_clear", [(2048, True), (3066, True), (3071, False), (3072, False), (4096, False)])
def test_comm_memory_guard(monkeypatch, free_mib, should_clear):
    calls = []

    def device_info(device):
        calls.append(("info", device))
        return free_mib * 1024**2, 16 * 1024**3

    def unexpected_stats(*args, **kwargs):
        pytest.fail("full memory statistics requested on the communication path")

    monkeypatch.setattr(memory_utils.accelerator, "current_device", lambda: 2)
    monkeypatch.setattr(memory_utils.accelerator, "mem_get_info", device_info)
    monkeypatch.setattr(memory_utils.accelerator, "memory_allocated", unexpected_stats)
    monkeypatch.setattr(memory_utils.accelerator, "memory_reserved", unexpected_stats)
    monkeypatch.setattr(memory_utils.psutil, "virtual_memory", unexpected_stats)
    monkeypatch.setattr(rpg, "clear_memory", lambda: calls.append("clear"))
    with rpg._wrap_low_level_call():
        calls.append("comm")

    assert calls == [("info", 2)] + (["clear"] if should_clear else []) + ["comm"]


@pytest.mark.unit
def test_comm_error_keeps_memory_diagnostics(monkeypatch):
    monkeypatch.setattr(rpg, "free_device_memory_gib", lambda: 4.0)
    monkeypatch.setattr(rpg, "print_memory", lambda msg: {"free_GB": 4.0})
    with pytest.raises(RuntimeError, match="collective failed") as exc:
        with rpg._wrap_low_level_call():
            raise RuntimeError("collective failed")
    assert "free_GB" in exc.value.__notes__[0]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Negative / boundary tests for the FSDP2 shard-consumption wiring on accelerate's FSDP2 route
(unsloth/models/fsdp2.py + fsdp2_load.py + tp_native._mesh_device_type): the consumption is gated to
the NPU route, `begin_shard` validation failures and `finish_shard` leftovers raise loudly instead of
being swallowed, and the sharded-load mesh follows the run's selected device on a dual CUDA+NPU host.
No GPU required."""

import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("accelerate")

from unsloth.models import fsdp2  # noqa: E402
from unsloth.models import fsdp2_load as load  # noqa: E402

_PRELOAD = load._PRELOAD
_PENDING = "_unsloth_fsdp2_pending"


def _preloaded_model():
    """A Linear whose weight looks like this rank's shard-loaded chunk (tagged _PRELOAD)."""
    model = torch.nn.Linear(4, 4)
    model.weight.__dict__[_PRELOAD] = {
        "shape": (4, 4),
        "world": 1,
        "rank": 0,
        "ranks": [0],
        "rows": (0, 4),
        "packed": False,
    }
    return model


def _mesh(ranks = (0,)):
    return types.SimpleNamespace(
        ndim = 1, mesh = types.SimpleNamespace(tolist = lambda: list(ranks))
    )


def _config(**kw):
    base = dict(shard_placement_fn = None, cpu_offload = False, ignored_params = None)
    base.update(kw)
    return types.SimpleNamespace(**base)


def test_npu_shard_consumption_is_gated_to_the_npu_device(monkeypatch):
    import unsloth.device_type as device_type

    monkeypatch.setattr(device_type, "get_device_type", lambda: "npu")
    assert fsdp2._npu_shard_consumption() is True
    monkeypatch.setattr(device_type, "get_device_type", lambda: "cuda")
    assert fsdp2._npu_shard_consumption() is False
    monkeypatch.setattr(device_type, "get_device_type", lambda: "hip")
    assert fsdp2._npu_shard_consumption() is False


def test_npu_shard_consumption_defaults_off_when_the_device_probe_raises(monkeypatch):
    import unsloth.device_type as device_type

    def boom():
        raise RuntimeError("no accelerator")

    monkeypatch.setattr(device_type, "get_device_type", boom)
    assert fsdp2._npu_shard_consumption() is False


def test_begin_shard_refuses_a_non_1d_mesh():
    with pytest.raises(RuntimeError, match = "1-D shard mesh"):
        load.begin_shard(_preloaded_model(), types.SimpleNamespace(ndim = 2), _config())


def test_begin_shard_refuses_a_shard_placement_fn():
    with pytest.raises(RuntimeError, match = "shard_placement_fn"):
        load.begin_shard(_preloaded_model(), _mesh(), _config(shard_placement_fn = object()))


def test_begin_shard_refuses_cpu_offload():
    with pytest.raises(RuntimeError, match = "cpu_offload"):
        load.begin_shard(_preloaded_model(), _mesh(), _config(cpu_offload = True))


def test_begin_shard_refuses_a_mesh_that_shards_over_different_ranks():
    with pytest.raises(RuntimeError, match = "sharded-load(ed)? over ranks"):
        load.begin_shard(_preloaded_model(), _mesh((0, 1)), _config())


def test_finish_shard_raises_on_chunks_outside_every_fsdp2_unit():
    """A chunk whose module accelerate's wrap left un-wrapped must fail loudly, not be left as a meta
    placeholder behind a silent `except` (the old behaviour)."""
    model = _preloaded_model()
    model.weight.__dict__[_PENDING] = True
    pending = {(id(model), "weight"): (torch.zeros(4, 4), model.weight.__dict__[_PRELOAD])}
    with pytest.raises(RuntimeError, match = "outside every"):
        load.finish_shard(model, pending)


def test_finish_shard_helper_re_raises_when_there_is_nothing_to_gather(monkeypatch):
    """A non-leftover finish_shard failure (no recoverable replicated chunks) propagates."""
    model = torch.nn.Linear(4, 4)  # no _PENDING params
    pending = {(id(model), "weight"): ("chunk", {})}

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(load, "finish_shard", boom)
    with pytest.raises(RuntimeError, match = "boom"):
        fsdp2._finish_shard(model, object(), pending)


def test_finish_shard_helper_gathers_out_of_unit_chunks_whole_then_finishes(monkeypatch):
    """A chunk left replicated by the accelerate wrap (outside every FSDP2 unit) is all-gathered whole
    first (like native shard_model's gather_replicated), then the in-unit chunks are finished — nothing
    silently dropped."""
    model = _preloaded_model()
    model.weight.__dict__[_PENDING] = True
    pending = {(id(model), "weight"): ("chunk", model.weight.__dict__[_PRELOAD])}
    calls = {"gather": 0, "finish": 0}

    def gather(model, pending, replicated, mesh, **kwargs):
        calls["gather"] += 1
        assert replicated == {model.weight}
        pending.clear()  # the out-of-unit chunk is consumed by the gather

    def finish(model, pending):
        calls["finish"] += 1
        assert not pending
        return 0

    monkeypatch.setattr(load, "gather_replicated", gather)
    monkeypatch.setattr(load, "finish_shard", finish)
    fsdp2._finish_shard(model, object(), pending)
    assert calls == {"gather": 1, "finish": 1}


def test_finish_shard_helper_does_not_gather_an_in_unit_chunk(monkeypatch):
    """A chunk that belongs to an FSDP2 unit must never be gathered whole: if finish_shard fails on it
    mid-loop (shape / dtype / OOM), the failure propagates instead of being mistaken for a replicated
    leftover (the old behaviour silently copied such a chunk and swallowed the error)."""
    from unsloth.models import fsdp2_native

    class _FakeFSDPModule(torch.nn.Module):
        def _get_fsdp_state(self):
            return self._state

    model = _FakeFSDPModule()
    model.weight = torch.nn.Parameter(torch.zeros(4, 4))
    model.weight.__dict__[_PENDING] = True
    pending = {(id(model), "weight"): ("chunk", {"shape": (4, 4)})}
    info = types.SimpleNamespace(
        module = model,
        param_name = "weight",
        shared_modules = (),
        shared_param_names = (),
    )
    model._state = types.SimpleNamespace(
        _fsdp_param_group = types.SimpleNamespace(
            fsdp_params = [types.SimpleNamespace(_module_info = info)]
        )
    )
    monkeypatch.setattr(fsdp2_native, "_fsdp_module_class", lambda: _FakeFSDPModule)

    calls = {"gather": 0}

    def gather(*args, **kwargs):
        calls["gather"] += 1

    def fail(model, pending):
        raise RuntimeError("shape mismatch")

    monkeypatch.setattr(load, "gather_replicated", gather)
    monkeypatch.setattr(load, "finish_shard", fail)
    with pytest.raises(RuntimeError, match = "shape mismatch"):
        fsdp2._finish_shard(model, object(), pending)
    assert calls["gather"] == 0


def test_sharded_load_mesh_follows_the_selected_device(monkeypatch):
    tp_native = pytest.importorskip("unsloth.models.tp_native")
    import unsloth.device_type as device_type

    monkeypatch.setattr(device_type, "get_device_type", lambda: "npu")
    assert tp_native._mesh_device_type() == "npu"
    monkeypatch.setattr(device_type, "get_device_type", lambda: "cuda")
    assert tp_native._mesh_device_type() == "cuda"
    monkeypatch.setattr(device_type, "get_device_type", lambda: "hip")
    assert tp_native._mesh_device_type() == "cuda"


def test_sharded_load_mesh_keeps_cuda_on_a_dual_cuda_npu_host(monkeypatch):
    """A dual CUDA+NPU host whose run selects CUDA must not get an npu mesh (the raw-probe bug)."""
    tp_native = pytest.importorskip("unsloth.models.tp_native")
    import unsloth.device_type as device_type

    monkeypatch.setattr(device_type, "get_device_type", lambda: "cuda")
    monkeypatch.setattr(torch, "npu", types.SimpleNamespace(is_available = lambda: True))
    assert tp_native._mesh_device_type() == "cuda"


def test_sharded_load_mesh_falls_back_to_the_raw_probes(monkeypatch):
    tp_native = pytest.importorskip("unsloth.models.tp_native")
    import unsloth.device_type as device_type

    def boom():
        raise RuntimeError("no accelerator")

    monkeypatch.setattr(device_type, "get_device_type", boom)
    monkeypatch.setattr(torch, "npu", types.SimpleNamespace(is_available = lambda: True))
    monkeypatch.setattr(torch, "cuda", types.SimpleNamespace(is_available = lambda: False))
    assert tp_native._mesh_device_type() == "npu"
    monkeypatch.setattr(torch, "npu", None)
    monkeypatch.setattr(torch, "cuda", types.SimpleNamespace(is_available = lambda: True))
    assert tp_native._mesh_device_type() == "cuda"
    monkeypatch.setattr(torch, "cuda", types.SimpleNamespace(is_available = lambda: False))
    assert tp_native._mesh_device_type() == "cpu"


def test_sharded_load_npu_probe_follows_the_selected_device(monkeypatch):
    """`fsdp2_load._npu_available` must match `fsdp2._npu_shard_consumption` (both `get_device_type`),
    not a raw `torch.npu` probe: on a dual CUDA+NPU host whose run selected CUDA it must be False, so a
    sharded load is never requested for chunks no shard-consumption path would consume (the raw-probe bug)."""
    import unsloth.device_type as device_type

    monkeypatch.setattr(device_type, "get_device_type", lambda: "npu")
    assert load._npu_available() is True
    monkeypatch.setattr(device_type, "get_device_type", lambda: "cuda")
    monkeypatch.setattr(torch, "npu", types.SimpleNamespace(is_available = lambda: True))
    assert load._npu_available() is False  # raw npu probe would have said True
    monkeypatch.setattr(device_type, "get_device_type", lambda: "hip")
    assert load._npu_available() is False


def test_sharded_load_npu_probe_defaults_off_when_the_device_probe_raises(monkeypatch):
    import unsloth.device_type as device_type

    def boom():
        raise RuntimeError("no accelerator")

    monkeypatch.setattr(device_type, "get_device_type", boom)
    monkeypatch.setattr(torch, "npu", types.SimpleNamespace(is_available = lambda: True))
    assert load._npu_available() is False


def test_decode_graphs_npu_probe_follows_the_selected_device(monkeypatch):
    """`_decode_graphs._is_npu_available` must follow `get_device_type` (not a raw `torch.npu` probe), so
    a dual CUDA+NPU host whose run selected CUDA keeps its CUDA-graph path (G5)."""
    dg = pytest.importorskip("unsloth.models._decode_graphs")

    monkeypatch.setattr(dg, "get_device_type", lambda: "npu")
    assert dg._is_npu_available() is True
    monkeypatch.setattr(dg, "get_device_type", lambda: "cuda")
    monkeypatch.setattr(torch, "npu", types.SimpleNamespace(is_available = lambda: True))
    assert dg._is_npu_available() is False
    monkeypatch.setattr(dg, "get_device_type", lambda: "hip")
    assert dg._is_npu_available() is False


def test_decode_graphs_new_graph_keeps_cuda_on_a_dual_cuda_npu_host(monkeypatch):
    """`_new_graph` must pick NPUGraph only when Ascend is the selected device; a dual host whose run
    selected CUDA gets `torch.cuda.CUDAGraph` (the raw `torch.npu` probe used to force NPUGraph)."""
    dg = pytest.importorskip("unsloth.models._decode_graphs")

    class _CUDAGraph:
        pass

    class _NPUGraph:
        pass

    monkeypatch.setattr(torch.cuda, "CUDAGraph", _CUDAGraph)
    monkeypatch.setattr(torch, "npu", types.SimpleNamespace(
        is_available = lambda: True,
        graphs = types.SimpleNamespace(NPUGraph = _NPUGraph),
    ))

    monkeypatch.setattr(dg, "get_device_type", lambda: "cuda")
    assert isinstance(dg._new_graph(), _CUDAGraph)

    monkeypatch.setattr(dg, "get_device_type", lambda: "npu")
    assert isinstance(dg._new_graph(), _NPUGraph)

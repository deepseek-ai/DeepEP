import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch


def _import_deep_ep_buffers_with_stub_c(monkeypatch, physical_domain_map):
    """Import deep_ep.buffers.{ep,bucket} with a lightweight stub `_C` module."""
    monkeypatch.setenv('EP_SUPPRESS_NCCL_CHECK', '1')
    monkeypatch.setenv('EP_NCCL_ROOT_DIR', '/tmp')
    stub_c = types.ModuleType('deep_ep._C')
    stub_c.EventHandle = type('EventHandle', (), {})
    stub_c.init_jit = MagicMock()
    stub_c.get_physical_domain_size = lambda handle: physical_domain_map[handle]
    stub_c.get_logical_domain_size = lambda handle, allow_hybrid: (
        (physical_domain_map[handle][0], physical_domain_map[handle][1])
        if (allow_hybrid and physical_domain_map[handle][1] > 1)
        else (1, physical_domain_map[handle][0] * physical_domain_map[handle][1])
    )
    stub_c.calculate_ep_buffer_size = MagicMock(return_value=4 * 1024 * 1024)
    stub_c.EPBuffer = MagicMock()
    stub_c.BucketBuffer = MagicMock()
    stub_c.destroy_nccl_comm = MagicMock()
    stub_c.get_num_allocation_alignment = lambda: 2 * 1024 * 1024
    stub_c.get_num_rdma_alignment = lambda: 64
    stub_c.get_num_tma_alignment = lambda: 32
    stub_c.topk_idx_t = torch.int64

    for mod_name in list(sys.modules):
        if mod_name == 'deep_ep' or mod_name.startswith('deep_ep.'):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)
    monkeypatch.setitem(sys.modules, 'deep_ep._C', stub_c)

    import deep_ep.buffers.bucket as bucket_mod
    import deep_ep.buffers.ep as ep_mod

    return stub_c, ep_mod, bucket_mod


def _make_ep_buffer_stub(ep_mod, *, num_rdma_ranks, num_nvlink_ranks, allow_hybrid_mode=False,
                         prefer_overlap_with_compute=True):
    buf = ep_mod.EPBuffer.__new__(ep_mod.EPBuffer)
    buf.num_rdma_ranks = num_rdma_ranks
    buf.num_nvlink_ranks = num_nvlink_ranks
    buf.num_ranks = num_rdma_ranks * num_nvlink_ranks
    buf.allow_hybrid_mode = allow_hybrid_mode and num_nvlink_ranks > 1
    if buf.allow_hybrid_mode:
        buf.num_scaleout_ranks = num_rdma_ranks
        buf.num_scaleup_ranks = num_nvlink_ranks
    else:
        buf.num_scaleout_ranks = 1
        buf.num_scaleup_ranks = buf.num_ranks
    buf.prefer_overlap_with_compute = prefer_overlap_with_compute
    return buf


def test_ep_get_theoretical_num_sms_single_gpu_per_node(monkeypatch):
    _, ep_mod, _ = _import_deep_ep_buffers_with_stub_c(monkeypatch, {})
    monkeypatch.setattr(
        torch.cuda,
        'get_device_properties',
        lambda _dev: SimpleNamespace(multi_processor_count=132),
    )

    nvlink_calls = []

    def fail_if_nvlink_queried():
        nvlink_calls.append(True)
        return 0.0

    monkeypatch.setattr(ep_mod, 'get_nvlink_gbs', fail_if_nvlink_queried)
    monkeypatch.setattr(ep_mod, 'get_rdma_gbs', lambda: 50.0)

    # 2 nodes x 1 GPU/node (direct mode and even if scaleout > 1): must not divide by nvlink_gbs == 0
    for force_scaleout in (False, True):
        buf = _make_ep_buffer_stub(ep_mod, num_rdma_ranks=2, num_nvlink_ranks=1, allow_hybrid_mode=False)
        if force_scaleout:
            buf.num_scaleout_ranks = 2
            buf.num_scaleup_ranks = 1
        num_sms = buf.get_theoretical_num_sms(num_experts=256, num_topk=8)
        assert isinstance(num_sms, int) and 4 <= num_sms <= 132 and num_sms % 4 == 0
    assert nvlink_calls == []


def test_ep_get_theoretical_num_sms_single_node_and_hybrid(monkeypatch):
    _, ep_mod, _ = _import_deep_ep_buffers_with_stub_c(monkeypatch, {})
    monkeypatch.setattr(
        torch.cuda,
        'get_device_properties',
        lambda _dev: SimpleNamespace(multi_processor_count=132),
    )
    monkeypatch.setattr(ep_mod, 'get_nvlink_gbs', lambda: 400.0)
    monkeypatch.setattr(ep_mod, 'get_rdma_gbs', lambda: 50.0)

    # Single node 8 GPUs (no RDMA traffic)
    buf_nvl = _make_ep_buffer_stub(ep_mod, num_rdma_ranks=1, num_nvlink_ranks=8, allow_hybrid_mode=True)
    sms_nvl = buf_nvl.get_theoretical_num_sms(num_experts=256, num_topk=8, rdma_gbs=0)
    assert 4 <= sms_nvl <= 132 and sms_nvl % 4 == 0

    # Multi-node 4x8 GPUs (hybrid)
    buf_hyb = _make_ep_buffer_stub(ep_mod, num_rdma_ranks=4, num_nvlink_ranks=8, allow_hybrid_mode=True)
    sms_hyb = buf_hyb.get_theoretical_num_sms(num_experts=256, num_topk=8)
    assert 4 <= sms_hyb <= 132 and sms_hyb % 4 == 0

    # EP=1 (no traffic at all)
    buf_one = _make_ep_buffer_stub(ep_mod, num_rdma_ranks=1, num_nvlink_ranks=1)
    assert buf_one.get_theoretical_num_sms(num_experts=256, num_topk=8) == 132

    # Missing RDMA bandwidth when RDMA traffic is required raises AssertionError (not ZeroDivisionError)
    monkeypatch.setattr(ep_mod, 'get_rdma_gbs', lambda: 0.0)
    buf_bad = _make_ep_buffer_stub(ep_mod, num_rdma_ranks=2, num_nvlink_ranks=1)
    with pytest.raises(AssertionError, match='RDMA bandwidth'):
        buf_bad.get_theoretical_num_sms(num_experts=256, num_topk=8)


@pytest.mark.parametrize(
    'domains,nvl_gbs,rdma_gbs,should_pass',
    [
        ([(2, 1)], 0.0, 50.0, True),       # 1-GPU-per-node RDMA-only
        ([(1, 8)], 400.0, 0.0, True),      # Single-node NVLink-only
        ([(2, 8)], 400.0, 50.0, True),     # Hybrid NVLink + RDMA
        ([(1, 1)], 0.0, 0.0, True),        # Single rank
        ([(2, 1)], 0.0, 0.0, False),       # RDMA-only missing RDMA bandwidth
        ([(1, 8)], 0.0, 50.0, False),      # NVLink-only missing NVLink bandwidth
        ([(2, 8)], 0.0, 50.0, False),      # Hybrid missing NVLink bandwidth
        ([(2, 8)], 400.0, 0.0, False),     # Hybrid missing RDMA bandwidth
    ],
)
def test_bucket_buffer_bandwidth_validation(monkeypatch, domains, nvl_gbs, rdma_gbs, should_pass):
    domain_map = {100 + idx: dom for idx, dom in enumerate(domains)}
    stub_c, _, bucket_mod = _import_deep_ep_buffers_with_stub_c(monkeypatch, domain_map)
    stub_c.BucketBuffer.return_value = SimpleNamespace(contexts=[], storage=torch.empty(0, dtype=torch.uint8))

    monkeypatch.setattr(bucket_mod, 'get_nvlink_gbs', lambda: nvl_gbs)
    monkeypatch.setattr(bucket_mod, 'get_rdma_gbs', lambda: rdma_gbs)

    groups = [
        SimpleNamespace(rank=lambda: 0, size=lambda d=dom: d[0] * d[1], _hid=100 + idx)
        for idx, dom in enumerate(domains)
    ]
    monkeypatch.setattr(
        bucket_mod.comm,
        'get_nccl_comm_handle',
        lambda grp: SimpleNamespace(get=lambda h=grp._hid: h),
    )

    if should_pass:
        buf = bucket_mod.BucketBuffer(groups, 2 * 1024 * 1024, explicitly_destroy=True)
        assert buf.num_bytes == 2 * 1024 * 1024
        args = stub_c.BucketBuffer.call_args.args
        expected_nvl = nvl_gbs if any(n > 1 for _, n in domains) else 0.0
        expected_rdma = rdma_gbs if any(r > 1 for r, _ in domains) else 0.0
        assert args[6] == expected_nvl
        assert args[7] == expected_rdma
    else:
        with pytest.raises(AssertionError):
            bucket_mod.BucketBuffer(groups, 2 * 1024 * 1024, explicitly_destroy=True)


@pytest.mark.parametrize(
    'num_rdma_ranks,num_nvl_ranks,requested_hybrid,expected_hybrid,expected_qps',
    [
        (2, 1, True, False, 17),   # 1-GPU-per-node disables hybrid mode automatically
        (2, 1, False, False, 17),  # Explicit direct mode stays direct
        (2, 8, True, True, 65),    # Multi-GPU nodes keep hybrid mode enabled
        (2, 8, False, False, 17),  # Explicit direct mode on multi-GPU nodes
    ],
)
def test_ep_buffer_disables_hybrid_mode_on_single_gpu_per_node(
    monkeypatch, num_rdma_ranks, num_nvl_ranks, requested_hybrid, expected_hybrid, expected_qps
):
    stub_c, ep_mod, _ = _import_deep_ep_buffers_with_stub_c(monkeypatch, {42: (num_rdma_ranks, num_nvl_ranks)})
    fake_context = SimpleNamespace(
        get_physical_domain_size=lambda: (num_rdma_ranks, num_nvl_ranks),
        get_logical_domain_size=lambda: (
            (num_rdma_ranks, num_nvl_ranks) if expected_hybrid else (1, num_rdma_ranks * num_nvl_ranks)
        ),
    )
    stub_c.EPBuffer.return_value = SimpleNamespace(context=fake_context, lb_storage=torch.empty(0, dtype=torch.uint8))

    monkeypatch.setattr(ep_mod, 'check_nvlink_connections', lambda _g: None)
    monkeypatch.setattr(ep_mod, 'check_fast_rdma_atomic_support', lambda: True)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    monkeypatch.setattr(ep_mod.comm, 'get_nccl_comm_handle', lambda _g: SimpleNamespace(get=lambda: 42))

    group = SimpleNamespace(
        rank=lambda: 0,
        size=lambda: num_rdma_ranks * num_nvl_ranks,
        barrier=lambda: None,
    )
    buf = ep_mod.EPBuffer(
        group,
        num_max_tokens_per_rank=128,
        hidden=6144,
        num_topk=8,
        allow_hybrid_mode=requested_hybrid,
        explicitly_destroy=True,
    )
    assert buf.allow_hybrid_mode is expected_hybrid
    assert buf.num_allocated_qps == expected_qps
    assert stub_c.calculate_ep_buffer_size.call_args.args[5] is expected_hybrid
    assert stub_c.EPBuffer.call_args.args[5] is expected_hybrid


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-v']))

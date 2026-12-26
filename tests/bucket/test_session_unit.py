import contextlib
import importlib.util
import os
import sys
import types
from typing import List, Optional, Sequence, Tuple

import torch


def _load_bucket_module():
    """Import ``deep_ep.buffers.bucket``, falling back to a CPU-only stub without polluting ``sys.modules``."""
    try:
        import deep_ep.buffers.bucket as bucket_mod
        return bucket_mod
    except (ImportError, OSError, AssertionError, TypeError):
        pass

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    before_keys = set(sys.modules)
    saved = {k: sys.modules[k] for k in before_keys if k == 'deep_ep' or k.startswith('deep_ep.')}

    try:
        pkg = types.ModuleType('deep_ep')
        pkg.__path__ = [os.path.join(repo_root, 'deep_ep')]
        sys.modules['deep_ep'] = pkg

        c_mod = types.ModuleType('deep_ep._C')
        c_mod.get_num_rdma_alignment = lambda: 64
        c_mod.get_num_allocation_alignment = lambda: 2 * 1024 * 1024

        class _StubEventHandle:
            def current_stream_wait(self) -> None:
                pass

        c_mod.EventHandle = _StubEventHandle
        sys.modules['deep_ep._C'] = c_mod

        spec = importlib.util.spec_from_file_location(
            'deep_ep.buffers.bucket',
            os.path.join(repo_root, 'deep_ep', 'buffers', 'bucket.py'),
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules['deep_ep.buffers.bucket'] = module
        spec.loader.exec_module(module)
        return module
    finally:
        for name in list(sys.modules):
            if (name == 'deep_ep' or name.startswith('deep_ep.')) and name not in saved:
                sys.modules.pop(name, None)
        for name, mod in saved.items():
            sys.modules[name] = mod


_bucket_mod = _load_bucket_module()
BucketBuffer = _bucket_mod.BucketBuffer
BucketSession = _bucket_mod.BucketSession
EventOverlap = _bucket_mod.EventOverlap


@contextlib.contextmanager
def _count_foreach_copies():
    orig = torch._foreach_copy_
    calls: List[int] = []

    def wrapped(self_list, other_list):
        calls.append(len(self_list))
        return orig(self_list, other_list)

    torch._foreach_copy_ = wrapped
    try:
        yield calls
    finally:
        torch._foreach_copy_ = orig


class _FakeGroup:
    def __init__(self, rank: int, size: int):
        self._rank = rank
        self._size = size

    def rank(self) -> int:
        return self._rank

    def size(self) -> int:
        return self._size


class _FakeContext:
    def __init__(self, num_rdma_ranks: int, num_nvl_ranks: int):
        self._phys = (num_rdma_ranks, num_nvl_ranks)

    def get_physical_domain_size(self) -> Tuple[int, int]:
        return self._phys


class _FakeEvent:
    def current_stream_wait(self) -> None:
        pass


class _SimBucketBuffer(BucketBuffer):
    """CPU simulator of ``BucketBuffer`` enforcing ``csrc/buffers/bucket.hpp`` contracts."""

    def __init__(self, peers: List['_SimBucketBuffer'], rank: int, num_ranks: int,
                 num_bytes: int, num_rdma_ranks: int):
        self.peers = peers
        self.num_bytes = num_bytes
        self.groups = [_FakeGroup(rank, num_ranks)]
        self.contexts = [_FakeContext(num_rdma_ranks, num_ranks // num_rdma_ranks)]
        # Seed storage with poison bytes so uninitialized reads are caught deterministically.
        self.storage = torch.full((num_bytes,), 0xA5, dtype=torch.uint8)
        self.pending_all_gather: Optional[List[Tuple[int, torch.Tensor, int]]] = None
        self.pending_reduce_scatter: Optional[List[Tuple[int, int, torch.Tensor, Optional[torch.Tensor], float]]] = None
        self.pending_all_reduce: Optional[List[Tuple[int, int, torch.Tensor, float]]] = None
        self.pending_ring: Optional[Tuple[List[Tuple[int, torch.Tensor, int]], int, bool]] = None

    def all_gather(self, srcs, dsts=None, group=None, num_sms=None):
        is_packed, srcs, dsts = self._pack_tensors(srcs, dsts)
        storage_begin = self.storage.data_ptr()
        rank_idx = self.groups[0].rank()
        num_ranks = self.groups[0].size()
        num_rdma_ranks = self.contexts[0].get_physical_domain_size()[0]
        assert not dsts or num_rdma_ranks == 1, 'Out-of-buffer inputs are only supported by the pure NVLink path'

        ops = []
        gathered = []
        for idx, src in enumerate(srcs):
            assert src.device == self.storage.device and src.is_contiguous(), 'all_gather source must be contiguous'
            assert src.numel() > 0
            num_shard_bytes = src.nbytes
            src_offset = src.data_ptr() - storage_begin
            if not dsts:
                bucket_offset = src_offset - rank_idx * num_shard_bytes
            else:
                dst = dsts[idx]
                assert dst.device == self.storage.device and dst.is_contiguous(), 'all_gather destination must be contiguous'
                assert dst.nbytes == num_ranks * num_shard_bytes
                bucket_offset = dst.data_ptr() - storage_begin

            assert (
                src_offset == bucket_offset + rank_idx * num_shard_bytes
                or src_offset + num_shard_bytes <= bucket_offset
                or src_offset >= bucket_offset + num_ranks * num_shard_bytes
            ), 'Input tensors overlapping with the output must be the local shard'
            assert 0 <= bucket_offset and bucket_offset + num_ranks * num_shard_bytes <= self.num_bytes, \
                f'Output tensors must belong to this BucketBuffer (offset={bucket_offset})'

            # Snapshot source bytes at launch (matching CE/RDMA push from src_offset -> peer bucket_offset + rank * shard)
            ops.append((bucket_offset, src.reshape(-1).view(torch.uint8).clone(), num_shard_bytes))
            gathered.append(
                self.storage.narrow(0, bucket_offset, num_ranks * num_shard_bytes).view(src.dtype)
            )

        self.pending_all_gather = ops
        self._flush_all_gather_if_ready()

        handle = EventOverlap(_FakeEvent())
        handle.register_hook_after_wait(lambda: gathered[0] if is_packed else gathered)
        return handle

    def _flush_all_gather_if_ready(self) -> None:
        if not all(peer.pending_all_gather is not None for peer in self.peers):
            return
        num_buckets = len(self.peers[0].pending_all_gather)
        for bucket_idx in range(num_buckets):
            # Model symmetric-memory writes faithfully: each rank writes to every peer at
            # its OWN bucket_offset + rank_idx * shard_bytes (just like csrc/kernels/bucket/all_gather.hpp).
            for src_rank, peer in enumerate(self.peers):
                bucket_offset, src_bytes, shard_bytes = peer.pending_all_gather[bucket_idx]
                dst_off = bucket_offset + src_rank * shard_bytes
                for dst_peer in self.peers:
                    dst_peer.storage.narrow(0, dst_off, shard_bytes).copy_(src_bytes)
        for peer in self.peers:
            peer.pending_all_gather = None

    def reduce_scatter(self, srcs, comm_precision='fp32', scale=1.0, group=None, num_sms=None, *, dsts=None):
        is_packed, srcs, dsts = self._pack_tensors(srcs, dsts)
        storage_begin = self.storage.data_ptr()
        rank_idx = self.groups[0].rank()
        num_ranks = self.groups[0].size()
        accumulate = len(dsts) > 0

        ops = []
        outputs = []
        for idx, src in enumerate(srcs):
            assert src.device == self.storage.device and src.is_contiguous()
            assert src.dtype == torch.float32 and src.numel() > 0
            assert src.nbytes % (num_ranks * 32) == 0
            src_offset = src.data_ptr() - storage_begin
            assert 0 <= src_offset and src_offset + src.nbytes <= self.num_bytes
            assert src_offset % 32 == 0
            shard_numel = src.numel() // num_ranks
            dst = (
                dsts[idx]
                if accumulate
                else src.view(-1)[rank_idx * shard_numel:(rank_idx + 1) * shard_numel]
            )
            if accumulate:
                assert dst.device == self.storage.device and dst.is_contiguous()
                assert dst.dtype == torch.float32 and dst.numel() == shard_numel
                dst_begin = dst.data_ptr()
                assert dst_begin + dst.nbytes <= src.data_ptr() or dst_begin >= src.data_ptr() + src.nbytes
            ops.append((src_offset, src.nbytes, src.view(-1).clone(), dst if accumulate else None, scale))
            outputs.append(dst)

        self.pending_reduce_scatter = ops
        self._flush_reduce_scatter_if_ready()

        handle = EventOverlap(_FakeEvent())
        handle.register_hook_after_wait(lambda: outputs[0] if is_packed else outputs)
        return handle

    def _flush_reduce_scatter_if_ready(self) -> None:
        if not all(peer.pending_reduce_scatter is not None for peer in self.peers):
            return
        num_ranks = len(self.peers)
        num_buckets = len(self.peers[0].pending_reduce_scatter)
        for bucket_idx in range(num_buckets):
            offsets = {peer.pending_reduce_scatter[bucket_idx][0] for peer in self.peers}
            assert len(offsets) == 1, f'Asymmetric reduce_scatter offsets across ranks: {offsets}'
            summed = sum(peer.pending_reduce_scatter[bucket_idx][2] for peer in self.peers)
            shard_numel = summed.numel() // num_ranks
            for rank_idx, peer in enumerate(self.peers):
                src_offset, num_bytes, _, acc_dst, scale = peer.pending_reduce_scatter[bucket_idx]
                shard = summed[rank_idx * shard_numel:(rank_idx + 1) * shard_numel] * scale
                if acc_dst is not None:
                    acc_dst.view(-1).add_(shard)
                else:
                    out_view = peer.storage.narrow(0, src_offset, num_bytes).view(torch.float32)
                    out_view[rank_idx * shard_numel:(rank_idx + 1) * shard_numel].copy_(shard)
        for peer in self.peers:
            peer.pending_reduce_scatter = None

    def all_reduce(self, srcs, scale=1.0, group=None, num_sms=None):
        is_packed, srcs = self._pack_tensors(srcs)
        storage_begin = self.storage.data_ptr()
        ops = []
        outputs = []
        for src in srcs:
            assert src.device == self.storage.device and src.is_contiguous()
            assert src.dtype == torch.float32 and src.numel() > 0
            assert src.nbytes % 32 == 0
            src_offset = src.data_ptr() - storage_begin
            assert 0 <= src_offset and src_offset + src.nbytes <= self.num_bytes
            assert src_offset % 32 == 0
            ops.append((src_offset, src.nbytes, src.view(-1).clone(), scale))
            outputs.append(src.view(-1))

        self.pending_all_reduce = ops
        self._flush_all_reduce_if_ready()

        handle = EventOverlap(_FakeEvent())
        handle.register_hook_after_wait(lambda: outputs[0] if is_packed else outputs)
        return handle

    def _flush_all_reduce_if_ready(self) -> None:
        if not all(peer.pending_all_reduce is not None for peer in self.peers):
            return
        num_buckets = len(self.peers[0].pending_all_reduce)
        for bucket_idx in range(num_buckets):
            offsets = {peer.pending_all_reduce[bucket_idx][0] for peer in self.peers}
            assert len(offsets) == 1, f'Asymmetric all_reduce offsets across ranks: {offsets}'
            summed = sum(peer.pending_all_reduce[bucket_idx][2] for peer in self.peers)
            for peer in self.peers:
                src_offset, num_bytes, _, scale = peer.pending_all_reduce[bucket_idx]
                peer.storage.narrow(0, src_offset, num_bytes).view(torch.float32).copy_(summed * scale)
        for peer in self.peers:
            peer.pending_all_reduce = None

    def ring_send_recv(self, srcs, dsts=None, shift=1, cyclic=False, group=None, num_sms=None):
        assert dsts is not None
        is_packed, srcs, dsts = self._pack_tensors(srcs, dsts)
        storage_begin = self.storage.data_ptr()
        num_rdma_ranks = self.contexts[0].get_physical_domain_size()[0]
        ops = []
        for src, dst in zip(srcs, dsts, strict=True):
            assert src.device == self.storage.device and dst.device == self.storage.device
            assert src.is_contiguous() and dst.is_contiguous() and src.numel() > 0
            assert src.dtype == dst.dtype and src.numel() == dst.numel()
            src_offset = src.data_ptr() - storage_begin
            dst_offset = dst.data_ptr() - storage_begin
            src_in_buffer = 0 <= src_offset and src_offset + src.nbytes <= self.num_bytes
            assert 0 <= dst_offset and dst_offset + dst.nbytes <= self.num_bytes
            assert src_offset + src.nbytes <= dst_offset or dst_offset + dst.nbytes <= src_offset
            if num_rdma_ranks > 1:
                assert src_in_buffer
                assert src_offset % 64 == 0 and dst_offset % 64 == 0
            ops.append((dst_offset, src.reshape(-1).view(torch.uint8).clone(), src.nbytes))

        self.pending_ring = (ops, shift, cyclic)
        self._flush_ring_if_ready()

        handle = EventOverlap(_FakeEvent())
        handle.register_hook_after_wait(lambda: dsts[0] if is_packed else dsts)
        return handle

    def _flush_ring_if_ready(self) -> None:
        if not all(peer.pending_ring is not None for peer in self.peers):
            return
        num_ranks = len(self.peers)
        num_buckets = len(self.peers[0].pending_ring[0])
        for bucket_idx in range(num_buckets):
            for rank_idx, peer in enumerate(self.peers):
                ops, shift, cyclic = peer.pending_ring
                dst_offset, src_bytes, num_bytes = ops[bucket_idx]
                dst_rank = (rank_idx + shift) % num_ranks if cyclic else rank_idx + shift
                if 0 <= dst_rank < num_ranks:
                    self.peers[dst_rank].storage.narrow(0, dst_offset, num_bytes).copy_(src_bytes)
        for peer in self.peers:
            peer.pending_ring = None


def _make_cluster(num_ranks: int = 4, num_bytes: int = 8192, num_rdma_ranks: int = 1) -> List[_SimBucketBuffer]:
    peers: List[_SimBucketBuffer] = []
    for rank in range(num_ranks):
        peers.append(_SimBucketBuffer(peers, rank, num_ranks, num_bytes, num_rdma_ranks))
    return peers


def _run_sessions(peers: List[_SimBucketBuffer]):
    sessions = [peer.session() for peer in peers]
    for s in sessions:
        s.__enter__()
    return sessions


def _exit_sessions(sessions: Sequence[BucketSession]) -> None:
    for s in sessions:
        s.__exit__(None, None, None)


def test_all_gather_registered_src_and_dst_both_orders():
    """session.allocate(shard) + session.allocate(full) must gather into dst on NVLink & RDMA."""
    num_ranks = 4
    shard_shape = (4, 4)  # 64 bytes per shard, 256 bytes gathered
    for num_rdma_ranks in (1, 2):
        for alloc_dst_first in (False, True):
            peers = _make_cluster(num_ranks=num_ranks, num_bytes=4096, num_rdma_ranks=num_rdma_ranks)
            sessions = _run_sessions(peers)
            try:
                srcs, dsts, expected_shards = [], [], []
                for r, s in enumerate(sessions):
                    if alloc_dst_first:
                        dst = s.allocate((num_ranks, *shard_shape), dtype=torch.float32)
                        src = s.allocate(shard_shape, dtype=torch.float32)
                    else:
                        src = s.allocate(shard_shape, dtype=torch.float32)
                        dst = s.allocate((num_ranks, *shard_shape), dtype=torch.float32)
                    data = torch.arange(16, dtype=torch.float32).view(shard_shape) + r * 100.0
                    src.copy_(data)
                    dst.fill_(-999.0)
                    srcs.append(src)
                    dsts.append(dst)
                    expected_shards.append(data)

                expected = torch.stack(expected_shards, dim=0)
                alloc_before = [s.num_allocated_bytes for s in sessions]
                with _count_foreach_copies() as copy_calls:
                    handles = [peers[r].all_gather(srcs[r], dsts=dsts[r]) for r in range(num_ranks)]
                    outs = [h.wait() for h in handles]

                # Pure NVLink uses CE directly (0 staging copies); RDMA copies src -> dst[rank] once per rank
                assert len(copy_calls) == (0 if num_rdma_ranks == 1 else num_ranks)
                for r in range(num_ranks):
                    assert outs[r].data_ptr() == dsts[r].data_ptr()
                    assert torch.equal(outs[r], expected), f'rdma={num_rdma_ranks}, dst_first={alloc_dst_first}, rank={r}'
                    # Source shard must remain untouched
                    assert torch.equal(srcs[r], expected_shards[r])
                    # Using registered dst must not consume extra session storage
                    assert sessions[r].num_allocated_bytes == alloc_before[r]
            finally:
                _exit_sessions(sessions)


def test_all_gather_registered_standalone_shard_with_external_and_none_dst():
    """Standalone session.allocate(shard) must not clobber prior live tensors or crash on rank >= 1."""
    num_ranks = 4
    for num_rdma_ranks in (1, 2):
        for use_ext_dst in (False, True):
            # Also test unaligned byte size (13B < 64B alignment, 4*13 = 52B < 64B padded size) and bfloat16/int32
            for shape, dtype in [
                ((16,), torch.float32),
                ((13,), torch.uint8),
                ((8, 4), torch.bfloat16),
                ((16,), torch.int32),
            ]:
                peers = _make_cluster(num_ranks=num_ranks, num_bytes=4096, num_rdma_ranks=num_rdma_ranks)
                sessions = _run_sessions(peers)
                try:
                    guards, srcs, ext_dsts, expected_shards = [], [], [], []
                    for r, s in enumerate(sessions):
                        # Earlier live tensor whose memory would be overwritten by offset = src_offset - r * shard_bytes
                        guard = s.allocate((num_ranks, 16), dtype=torch.float32)
                        guard.fill_(777.0 + r)
                        src = s.allocate(shape, dtype=dtype)
                        data = torch.arange(src.numel(), dtype=torch.int64).add(r * 20).to(dtype).view(shape)
                        src.copy_(data)
                        guards.append(guard)
                        srcs.append(src)
                        expected_shards.append(data)
                        ext_dsts.append(torch.zeros((num_ranks, *shape), dtype=dtype) if use_ext_dst else None)

                    expected = torch.stack(expected_shards, dim=0)
                    handles = [peers[r].all_gather(srcs[r], dsts=ext_dsts[r]) for r in range(num_ranks)]
                    outs = [h.wait() for h in handles]

                    # All ranks must advance session allocation symmetrically
                    assert len({s.num_allocated_bytes for s in sessions}) == 1
                    for r in range(num_ranks):
                        if use_ext_dst:
                            assert outs[r].data_ptr() == ext_dsts[r].data_ptr()
                            assert torch.equal(outs[r], expected)
                        else:
                            assert torch.equal(outs[r], expected.view(-1))
                        assert torch.equal(srcs[r], expected_shards[r])
                        assert torch.equal(guards[r], torch.full_like(guards[r], 777.0 + r))
                finally:
                    _exit_sessions(sessions)


def test_all_gather_subslice_of_larger_session_allocation():
    """Gathering a sub-slice of a larger session allocation must not corrupt siblings or deadlock rank 0."""
    num_ranks = 4
    shard_shape = (16,)
    for num_rdma_ranks in (1, 2):
        for slice_idx in ((0, 0), (1, 0)):
            peers = _make_cluster(num_ranks=num_ranks, num_bytes=8192, num_rdma_ranks=num_rdma_ranks)
            sessions = _run_sessions(peers)
            try:
                bigs, srcs, ext_dsts, expected_shards, snapshots = [], [], [], [], []
                for r, s in enumerate(sessions):
                    # Allocation holds 2 * num_ranks shards (512B > 256B num_buffer_bytes)
                    big = s.allocate((2, num_ranks, *shard_shape), dtype=torch.float32)
                    big.fill_(-7.0 - r)
                    src = big[slice_idx[0], slice_idx[1]]
                    data = torch.arange(16, dtype=torch.float32) + (r + 1) * 10.0
                    src.copy_(data)
                    bigs.append(big)
                    srcs.append(src)
                    snapshots.append(big.clone())
                    expected_shards.append(data)
                    ext_dsts.append(torch.zeros((num_ranks, *shard_shape), dtype=torch.float32))

                handles = [peers[r].all_gather(srcs[r], dsts=ext_dsts[r]) for r in range(num_ranks)]
                outs = [h.wait() for h in handles]
                expected = torch.stack(expected_shards, dim=0)

                assert len({s.num_allocated_bytes for s in sessions}) == 1
                for r in range(num_ranks):
                    assert torch.equal(outs[r], expected)
                    # Entire parent allocation must remain untouched
                    assert torch.equal(bigs[r], snapshots[r])

                # Explicit registered sub-buffer dsts=big[0] with src=big[0, rank] stays zero-copy & zero-alloc
                alloc_before = [s.num_allocated_bytes for s in sessions]
                for r in range(num_ranks):
                    bigs[r][0, r].fill_(100.0 + r)
                with _count_foreach_copies() as copy_calls:
                    handles = [peers[r].all_gather(bigs[r][0, r], dsts=bigs[r][0]) for r in range(num_ranks)]
                    outs = [h.wait() for h in handles]
                assert len(copy_calls) == 0
                expected_inplace = torch.stack([torch.full(shard_shape, 100.0 + r) for r in range(num_ranks)], dim=0)
                for r in range(num_ranks):
                    assert outs[r].data_ptr() == bigs[r][0].data_ptr()
                    assert torch.equal(outs[r], expected_inplace)
                    assert sessions[r].num_allocated_bytes == alloc_before[r]
            finally:
                _exit_sessions(sessions)


def test_ring_send_recv_followed_by_all_gather_in_session():
    """Chaining ring_send_recv -> all_gather inside one session must work on NVLink & RDMA."""
    num_ranks = 4
    shard_shape = (32,)
    for num_rdma_ranks in (1, 2):
        peers = _make_cluster(num_ranks=num_ranks, num_bytes=8192, num_rdma_ranks=num_rdma_ranks)
        sessions = _run_sessions(peers)
        try:
            send_shards = [
                torch.arange(32, dtype=torch.float32) + r * 50.0 for r in range(num_ranks)
            ]
            ring_handles = [
                peers[r].ring_send_recv(send_shards[r], shift=1, cyclic=True) for r in range(num_ranks)
            ]
            recv_shards = [h.wait() for h in ring_handles]

            # rank r received send_shards[(r - 1) % num_ranks]
            expected_recv = [send_shards[(r - 1) % num_ranks] for r in range(num_ranks)]
            for r in range(num_ranks):
                assert torch.equal(recv_shards[r], expected_recv[r])

            ext_dsts = [torch.empty((num_ranks, *shard_shape), dtype=torch.float32) for _ in range(num_ranks)]
            ag_handles = [peers[r].all_gather(recv_shards[r], dsts=ext_dsts[r]) for r in range(num_ranks)]
            ag_outs = [h.wait() for h in ag_handles]

            expected_ag = torch.stack(expected_recv, dim=0)
            assert len({s.num_allocated_bytes for s in sessions}) == 1
            for r in range(num_ranks):
                assert torch.equal(ag_outs[r], expected_ag)
                assert torch.equal(recv_shards[r], expected_recv[r])
        finally:
            _exit_sessions(sessions)


def test_all_gather_unregistered_non_contiguous_src():
    """Unregistered non-contiguous inputs must work on both pure NVLink and RDMA."""
    num_ranks = 4
    for num_rdma_ranks in (1, 2):
        peers = _make_cluster(num_ranks=num_ranks, num_bytes=4096, num_rdma_ranks=num_rdma_ranks)
        sessions = _run_sessions(peers)
        try:
            srcs, expected_shards = [], []
            for r in range(num_ranks):
                full = torch.arange(128, dtype=torch.float32).view(4, 32) + r * 1000.0
                slc = full[:, ::2]  # non-contiguous (4, 16)
                assert not slc.is_contiguous()
                srcs.append(slc)
                expected_shards.append(slc.contiguous())

            ext_dsts = [torch.empty((num_ranks, 4, 16), dtype=torch.float32) for _ in range(num_ranks)]
            handles = [peers[r].all_gather(srcs[r], dsts=ext_dsts[r]) for r in range(num_ranks)]
            outs = [h.wait() for h in handles]
            expected = torch.stack(expected_shards, dim=0)
            for r in range(num_ranks):
                assert torch.equal(outs[r], expected)
        finally:
            _exit_sessions(sessions)


def test_inplace_all_gather_and_rs_ag_reuse_without_extra_allocation():
    """Existing in-place all_gather (test_session.py) and rs_ag (test_mixed.py) must keep zero extra allocation."""
    num_ranks = 4
    shard_numel = 32
    full_numel = num_ranks * shard_numel
    for num_rdma_ranks in (1, 2):
        peers = _make_cluster(num_ranks=num_ranks, num_bytes=4096, num_rdma_ranks=num_rdma_ranks)
        sessions = _run_sessions(peers)
        try:
            # Pattern 1: session.allocate((num_ranks, shard_numel)) + all_gather(buf[rank]) (test_session.py)
            bufs, shard_data = [], []
            for r, s in enumerate(sessions):
                buf = s.allocate((num_ranks, shard_numel), dtype=torch.float32)
                data = torch.arange(shard_numel, dtype=torch.float32) + r * 10.0
                buf[r].copy_(data)
                bufs.append(buf)
                shard_data.append(data)

            alloc_before = [s.num_allocated_bytes for s in sessions]
            with _count_foreach_copies() as copy_calls:
                handles = [peers[r].all_gather(bufs[r][r]) for r in range(num_ranks)]
                outs = [h.wait() for h in handles]
            assert len(copy_calls) == 0
            expected = torch.stack(shard_data, dim=0).view(-1)
            for r in range(num_ranks):
                assert outs[r].data_ptr() == bufs[r].data_ptr()
                assert torch.equal(outs[r], expected)
                assert sessions[r].num_allocated_bytes == alloc_before[r]

            # Pattern 1b: explicit registered dst with src == dst[rank] (zero copy & zero extra alloc)
            for r in range(num_ranks):
                bufs[r].fill_(-1.0)
                bufs[r][r].copy_(shard_data[r] + 5.0)
            with _count_foreach_copies() as copy_calls:
                handles = [peers[r].all_gather(bufs[r][r], dsts=bufs[r]) for r in range(num_ranks)]
                outs = [h.wait() for h in handles]
            assert len(copy_calls) == 0
            for r in range(num_ranks):
                assert outs[r].data_ptr() == bufs[r].data_ptr()
                assert torch.equal(outs[r], torch.stack([d + 5.0 for d in shard_data], dim=0))
                assert sessions[r].num_allocated_bytes == alloc_before[r]

            # Pattern 2: reduce_scatter(ext_src) -> all_gather(shards, dsts=ext_src) (test_mixed.py rs_ag)
            ext_sources = [
                torch.arange(full_numel, dtype=torch.float32) + r * 100.0 for r in range(num_ranks)
            ]
            expected_sum = sum(ext_sources)
            rs_handles = [peers[r].reduce_scatter(ext_sources[r]) for r in range(num_ranks)]
            shards = [h.wait() for h in rs_handles]
            alloc_after_rs = [s.num_allocated_bytes for s in sessions]

            ag_handles = [peers[r].all_gather(shards[r], dsts=ext_sources[r]) for r in range(num_ranks)]
            ag_outs = [h.wait() for h in ag_handles]
            for r in range(num_ranks):
                assert ag_outs[r].data_ptr() == ext_sources[r].data_ptr()
                assert torch.equal(ag_outs[r], expected_sum)
                assert sessions[r].num_allocated_bytes == alloc_after_rs[r]
        finally:
            _exit_sessions(sessions)


def test_batched_mixed_all_gather_and_guard_checks():
    """Batched mixed-dtype inputs work; illegal overlap, non-contiguous registered src, and OOB fail cleanly."""
    num_ranks = 4
    shard_shape = (16,)
    for num_rdma_ranks in (1, 2):
        peers = _make_cluster(num_ranks=num_ranks, num_bytes=8192, num_rdma_ranks=num_rdma_ranks)
        sessions = _run_sessions(peers)
        try:
            s0s, d0s, s1s, d1s, s2_fulls, s2s = [], [], [], [], [], []
            exp0, exp1, exp2 = [], [], []
            for r, s in enumerate(sessions):
                s0 = s.allocate(shard_shape, dtype=torch.bfloat16)
                d0 = s.allocate((num_ranks, *shard_shape), dtype=torch.bfloat16)
                s0.fill_(1.0 + r)
                d0.fill_(-1.0)
                s1 = (torch.arange(32, dtype=torch.int32) + r * 10)[::2]  # non-contiguous external
                d1 = torch.empty((num_ranks, *shard_shape), dtype=torch.int32)
                s2_full = s.allocate((num_ranks, *shard_shape), dtype=torch.float32)
                s2_full.fill_(-2.0)
                s2_full[r].fill_(50.0 + r)

                s0s.append(s0); d0s.append(d0); exp0.append(s0.clone())
                s1s.append(s1); d1s.append(d1); exp1.append(s1.contiguous())
                s2_fulls.append(s2_full); s2s.append(s2_full[r]); exp2.append(s2_full[r].clone())

            handles = [
                peers[r].all_gather([s0s[r], s1s[r], s2s[r]], dsts=[d0s[r], d1s[r], s2_fulls[r]])
                for r in range(num_ranks)
            ]
            outs = [h.wait() for h in handles]
            for r in range(num_ranks):
                assert torch.equal(outs[r][0], torch.stack(exp0, dim=0))
                assert torch.equal(outs[r][1], torch.stack(exp1, dim=0))
                assert torch.equal(outs[r][2], torch.stack(exp2, dim=0))

            # Illegal overlap: passing dst[0] on rank 1 with dsts=dst must raise AssertionError
            try:
                peers[1].all_gather(d0s[1][0], dsts=d0s[1])
                raise RuntimeError('Expected AssertionError for overlapping src != dst[rank]')
            except AssertionError:
                pass

            # Partial byte-level overlap inside dst must raise AssertionError
            d0_off = d0s[0].data_ptr() - peers[0].storage.data_ptr()
            partial = peers[0].storage.narrow(0, d0_off + 16, s0s[0].nbytes).view(torch.bfloat16)
            try:
                peers[0].all_gather(partial, dsts=d0s[0])
                raise RuntimeError('Expected AssertionError for partial byte-level overlap')
            except AssertionError:
                pass

            # Non-contiguous strided registered src must raise AssertionError even with registered dst
            strided_reg = s2_fulls[0][:, ::4]
            assert not strided_reg.is_contiguous()
            try:
                peers[0].all_gather(strided_reg, dsts=s2_fulls[0])
                raise RuntimeError('Expected AssertionError for non-contiguous registered src')
            except AssertionError:
                pass

            # Illegal wrong-rank shard inside a full allocation without dsts must raise AssertionError (no wrap)
            try:
                peers[1].all_gather(s2_fulls[1][0])
                raise RuntimeError('Expected AssertionError for out-of-allocation in-place shard')
            except AssertionError:
                pass
        finally:
            _exit_sessions(sessions)

    # Expanded non-contiguous view near storage_end must still be classified as registered and rejected
    for num_rdma_ranks in (1, 2):
        peers = _make_cluster(num_ranks=4, num_bytes=256, num_rdma_ranks=num_rdma_ranks)
        with peers[3].session() as s:
            dst = s.allocate((4, 16), dtype=torch.float32)  # exact [0..256)
            expanded_near_end = dst[3, 11:13].expand(8, 2)  # data_ptr=236, nbytes=64 -> 300 > 256
            assert not expanded_near_end.is_contiguous()
            try:
                peers[3].all_gather(expanded_near_end, dsts=dst)
                raise RuntimeError('Expected AssertionError for expanded registered view near storage_end')
            except AssertionError:
                pass

    # Pre-session BufferAllocator-style registered src + registered dst works with zero session allocation
    for num_rdma_ranks in (1, 2):
        peers = _make_cluster(num_ranks=4, num_bytes=4096, num_rdma_ranks=num_rdma_ranks)
        pre_srcs = [p.storage.narrow(0, 0, 64).view(torch.float32) for p in peers]
        pre_dsts = [p.storage.narrow(0, 256, 256).view(torch.float32).view(4, 16) for p in peers]
        expected_shards = []
        for r in range(4):
            data = torch.arange(16, dtype=torch.float32) + r * 30.0
            pre_srcs[r].copy_(data)
            pre_dsts[r].fill_(-5.0)
            expected_shards.append(data)
        sessions = _run_sessions(peers)
        try:
            handles = [peers[r].all_gather(pre_srcs[r], dsts=pre_dsts[r]) for r in range(4)]
            outs = [h.wait() for h in handles]
            expected = torch.stack(expected_shards, dim=0)
            for r in range(4):
                assert sessions[r].num_allocated_bytes == 0
                assert outs[r].data_ptr() == pre_dsts[r].data_ptr()
                assert torch.equal(outs[r], expected)
        finally:
            _exit_sessions(sessions)

    # Pre-session registered standalone shard at offset 0 must fail cleanly on rank 1 instead of negative narrow wrap
    peers = _make_cluster(num_ranks=4, num_bytes=4096, num_rdma_ranks=1)
    pre_src = peers[1].storage.narrow(0, 0, 64).view(torch.float32)
    with peers[1].session():
        try:
            peers[1].all_gather(pre_src)
            raise RuntimeError('Expected AssertionError for negative in-place offset')
        except AssertionError:
            pass


def test_single_rank_and_session_reuse_and_reduce_scatter_chain():
    """Cover num_ranks=1, re-entering a BucketSession, and reduce_scatter(dsts=reg) -> all_gather(reg)."""
    # num_ranks == 1
    peers1 = _make_cluster(num_ranks=1, num_bytes=4096, num_rdma_ranks=1)
    session = peers1[0].session()
    with session:
        reg_src = session.allocate((16,), dtype=torch.float32)
        reg_src.copy_(torch.arange(16, dtype=torch.float32))
        reg_dst = session.allocate((1, 16), dtype=torch.float32)
        out_reg = peers1[0].all_gather(reg_src, dsts=reg_dst).wait()
        assert out_reg.data_ptr() == reg_dst.data_ptr()
        assert torch.equal(out_reg, reg_src.view(1, 16))

        out_inplace = peers1[0].all_gather(reg_src).wait()
        assert out_inplace.data_ptr() == reg_src.data_ptr()
        assert torch.equal(out_inplace, reg_src)

        ext_nc = torch.arange(32, dtype=torch.float32)[::2]
        out_nc = peers1[0].all_gather(ext_nc).wait()
        assert torch.equal(out_nc, ext_nc.contiguous())

    # Re-entering the same BucketSession instance must reset _allocations cleanly
    with session:
        assert session.num_allocated_bytes == 0
        fresh = session.allocate((16,), dtype=torch.float32)
        fresh.fill_(42.0)
        assert torch.equal(peers1[0].all_gather(fresh).wait(), fresh)

    # reduce_scatter(dsts=reg_acc) -> all_gather(reg_acc) + all_reduce regression
    num_ranks = 4
    full_numel = 64  # 256B = 4 * 64B (32B TMA aligned per shard)
    peers = _make_cluster(num_ranks=num_ranks, num_bytes=4096, num_rdma_ranks=2)
    sessions = _run_sessions(peers)
    try:
        rs_srcs = [torch.arange(full_numel, dtype=torch.float32) + r for r in range(num_ranks)]
        reg_accs = [sessions[r].allocate((full_numel // num_ranks,), dtype=torch.float32) for r in range(num_ranks)]
        for r in range(num_ranks):
            reg_accs[r].fill_(10.0)
        rs_handles = [peers[r].reduce_scatter(rs_srcs[r], scale=0.5, dsts=reg_accs[r]) for r in range(num_ranks)]
        rs_outs = [h.wait() for h in rs_handles]
        total = sum(rs_srcs) * 0.5
        expected_shards = []
        for r in range(num_ranks):
            exp_shard = 10.0 + total[r * 16:(r + 1) * 16]
            assert rs_outs[r].data_ptr() == reg_accs[r].data_ptr()
            assert torch.equal(rs_outs[r], exp_shard)
            expected_shards.append(exp_shard)

        # Follow up by gathering the registered accumulator shard into an external buffer
        ag_dsts = [torch.empty((num_ranks, 16), dtype=torch.float32) for _ in range(num_ranks)]
        ag_handles = [peers[r].all_gather(reg_accs[r], dsts=ag_dsts[r]) for r in range(num_ranks)]
        ag_outs = [h.wait() for h in ag_handles]
        expected_ag = torch.stack(expected_shards, dim=0)
        for r in range(num_ranks):
            assert torch.equal(ag_outs[r], expected_ag)
            assert torch.equal(reg_accs[r], expected_shards[r])

        # all_reduce with registered src
        ar_srcs = [sessions[r].allocate((full_numel,), dtype=torch.float32) for r in range(num_ranks)]
        for r in range(num_ranks):
            ar_srcs[r].fill_(float(r + 1))
        ar_handles = [peers[r].all_reduce(ar_srcs[r], scale=2.0) for r in range(num_ranks)]
        ar_outs = [h.wait() for h in ar_handles]
        for r in range(num_ranks):
            assert torch.equal(ar_outs[r], torch.full((full_numel,), 20.0))
    finally:
        _exit_sessions(sessions)


if __name__ == '__main__':
    test_all_gather_registered_src_and_dst_both_orders()
    test_all_gather_registered_standalone_shard_with_external_and_none_dst()
    test_all_gather_subslice_of_larger_session_allocation()
    test_ring_send_recv_followed_by_all_gather_in_session()
    test_all_gather_unregistered_non_contiguous_src()
    test_inplace_all_gather_and_rs_ag_reuse_without_extra_allocation()
    test_batched_mixed_all_gather_and_guard_checks()
    test_single_rank_and_session_reuse_and_reduce_scatter_chain()
    print('All BucketSession unit tests passed.')

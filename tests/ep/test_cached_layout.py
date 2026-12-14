"""Round-trip cached dispatches with compact and expanded expert layouts."""

import argparse
from unittest.mock import patch

import torch
import torch.distributed as dist

import deep_ep
from deep_ep.utils.envs import init_dist


def check_layout(buffer: deep_ep.EPBuffer, expand: bool, sync: bool, deferred: bool):
    rank, size = dist.get_rank(), dist.get_world_size()
    num_tokens = 33 - rank
    rows = torch.arange(num_tokens, device='cuda')
    # Some tokens select two experts on one rank, others span two ranks.
    first = rows % size
    second = (first + rows % 2) % size
    idx = torch.stack((4 * first, 4 * second + 1), dim=1).to(deep_ep.topk_idx_t)
    x = (rows + rank + 1).to(torch.bfloat16)[:, None].expand(-1, 2048).contiguous()
    weights = torch.ones_like(idx, dtype=torch.float)
    options = dict(async_with_compute_stream=deferred, defer_epilogue=deferred)

    def dispatch(data, **kwargs):
        result = buffer.dispatch(data, num_sms=8, **options, **kwargs)
        return result.current_stream_wait() if deferred else result[:-1]

    fresh_layout = dict(do_expand=True) if expand else {}
    initial, _, _, handle = dispatch(x, topk_idx=idx, topk_weights=weights, num_experts=size * 4,
                                     expert_alignment=16, do_cpu_sync=sync, **fresh_layout)
    assert handle.do_expand == expand
    metadata = handle.recv_src_metadata.clone()
    count = handle.psum_num_recv_tokens_per_scaleup_rank[-1].item()
    slots = metadata[:count, 2:]
    valid = slots[slots >= 0] if expand else torch.arange(count, device='cuda')

    # Reuse the same routing with new data, both implicitly and explicitly.
    for step, layout in enumerate(({}, dict(do_expand=expand), {}), 1):
        data = x + step
        recv, recv_idx, recv_weights, cached = dispatch(
            data, handle=handle, topk_weights=weights * step,
            do_zero_padding=expand and step > 1, **layout)
        assert cached is handle and torch.equal(handle.recv_src_metadata, metadata)
        assert recv.shape == initial.shape and (recv_idx is None) == expand
        assert torch.equal(recv[valid], initial[valid] + step)
        if expand:
            assert recv_weights.shape == (recv.size(0),)
            assert (recv_weights[valid] == step).all()
        else:
            assert recv_weights.shape == recv_idx.shape == (recv.size(0), 2)

        result = buffer.combine(recv, handle=cached, **options)
        combined = result.current_stream_wait()[0] if deferred else result[0]
        # Compact dispatch emits once per destination rank, expanded once per expert.
        expected = data * (2 if expand else (1 + rows % 2)[:, None])
        assert torch.equal(combined, expected)

    # Never launch a collective with incompatible slot metadata, even on a regression.
    with patch.object(buffer, 'runtime') as runtime:
        try:
            dispatch(x, handle=handle, do_expand=not expand)
        except ValueError as exc:
            assert 'do_expand' in str(exc)
        else:
            raise AssertionError('Accepted a layout that conflicts with the cached handle')
        runtime.dispatch.assert_not_called()


@torch.inference_mode()
def test_loop(local_rank: int, num_processes: int):
    _, _, group = init_dist(local_rank, num_processes)
    dist.barrier(group=group)
    buffer = deep_ep.EPBuffer(group, num_max_tokens_per_rank=64, hidden=2048, num_topk=2,
                              explicitly_destroy=True)
    try:
        for expand in (True, False):
            for sync in (True, False):
                for deferred in (False, True):
                    check_layout(buffer, expand, sync, deferred)
                    if local_rank == 0:
                        print(f'Passed {expand=}, {sync=}, {deferred=}', flush=True)
    finally:
        buffer.destroy()
        dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--num-processes', type=int, default=2)
    args = parser.parse_args()
    assert args.num_processes in (2, 4, 8)
    torch.multiprocessing.spawn(test_loop, args=(args.num_processes,), nprocs=args.num_processes)

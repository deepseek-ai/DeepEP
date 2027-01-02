# SPDX-License-Identifier: MIT

import argparse
import torch
import torch.distributed as dist

import deep_ep
from deep_ep.utils.envs import init_dist


def test_loop(local_rank: int, num_local_ranks: int):
    rank, num_ranks, group = init_dist(local_rank, num_local_ranks)
    num_max_tokens, hidden, num_topk = 128, 4096, 4
    num_tokens, num_experts = num_max_tokens - rank % 32, num_ranks * 8
    buffer = deep_ep.EPBuffer(group, num_max_tokens_per_rank=num_max_tokens, hidden=hidden,
                              num_topk=num_topk, explicitly_destroy=True)
    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
    scores = torch.rand((num_tokens, num_experts), dtype=torch.float, device='cuda')
    weights, topk_idx = scores.topk(num_topk, dim=-1)

    for do_expand in (False, True):
        recv_x, _, recv_weights, handle, _ = buffer.dispatch(
            x, topk_idx=topk_idx.to(deep_ep.topk_idx_t), topk_weights=weights,
            num_experts=num_experts, do_expand=do_expand, do_cpu_sync=True)
        for use_fp32_output in (False, True):
            params = dict(topk_weights=recv_weights, bias=x, use_fp32_output=use_fp32_output)
            expected, expected_weights, _ = buffer.combine(recv_x, handle, **params)
            storage = torch.full((num_tokens + 2, hidden), float('nan'), device='cuda', dtype=expected.dtype)
            out = storage[1:-1]
            for async_with_compute_stream, defer_epilogue in ((False, False), (True, False), (True, True)):
                out.fill_(float('nan'))
                result = buffer.combine(recv_x, handle, out=out, **params,
                                        async_with_compute_stream=async_with_compute_stream,
                                        allocate_on_comm_stream=async_with_compute_stream,
                                        defer_epilogue=defer_epilogue)
                if defer_epilogue:
                    actual, actual_weights = result.current_stream_wait()
                else:
                    actual, actual_weights, event = result
                    if async_with_compute_stream:
                        event.current_stream_wait()
                assert actual.data_ptr() == out.data_ptr()
                assert torch.equal(actual, expected) and torch.equal(actual_weights, expected_weights)
                assert storage[0].isnan().all() and storage[-1].isnan().all()

    # Reject invalid destinations before any communication or stream switch.
    misaligned = torch.empty(x.numel() + 1, device='cuda', dtype=x.dtype)[1:].view_as(x)
    for out in (x, x.float(), x[:-1], x.t().contiguous().t(), misaligned):
        stream = torch.cuda.current_stream()
        try:
            buffer.combine(recv_x, handle, bias=x, out=out, allocate_on_comm_stream=True)
        except RuntimeError as error:
            assert 'Assertion' in str(error)
        else:
            raise AssertionError('Invalid combine output was accepted')
        assert torch.cuda.current_stream() == stream

    dist.barrier()
    if rank == 0:
        print('All combine output tests passed')
    buffer.destroy()
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test a preallocated EP combine output')
    parser.add_argument('--num-processes', type=int, default=8)
    args = parser.parse_args()
    torch.multiprocessing.spawn(test_loop, args=(args.num_processes, ), nprocs=args.num_processes)

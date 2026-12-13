"""Exercise NVLink combine with expanded expert outputs and changing routes."""
import argparse

import torch
import torch.distributed as dist

import deep_ep
from deep_ep.utils.envs import init_dist


@torch.inference_mode()
def test(rank: int, world_size: int, hidden: int, multiple: bool, offset: bool):
    _, _, group = init_dist(rank, world_size)
    dist.barrier(group=group)
    torch.manual_seed(rank + 837)
    buffer = deep_ep.EPBuffer(group, num_max_tokens_per_rank=1024, hidden=hidden,
                              num_topk=8, allow_multiple_reduction=multiple, explicitly_destroy=True)
    try:
        for tokens in (1, 67, 128, 1024):
            rows = torch.arange(max(tokens - rank, 1), device='cuda')[:, None]
            slots = torch.arange(8, device='cuda')[None, :]
            cols = torch.arange(hidden, device='cuda')[None, :]
            x = ((rows + 5 * cols + rank) % 13 - 6).to(torch.bfloat16)

            # A contiguous tensor can start at a non-vector-aligned address.
            # Offset one rank only to also exercise mixed inputs in a collective.
            def as_input(tensor):
                if not offset or rank != 0:
                    return tensor
                storage = tensor.new_empty(tensor.numel() + 1)
                return storage[1:].view_as(tensor).copy_(tensor)

            x = as_input(x)
            idx = torch.empty((len(rows), 8), dtype=deep_ep.topk_idx_t, device='cuda')
            weights = (slots + 1).expand_as(idx).float().contiguous()

            def forward():
                recv, _, recv_weights, handle, _ = buffer.dispatch(
                    x, topk_idx=idx, topk_weights=weights, num_experts=256, expert_alignment=128,
                    do_cpu_sync=False, do_expand=True, num_sms=8)
                # Make every local expert contribution distinguishable by top-k slot and rank.
                expert_out = recv + (recv_weights[:, None] + rank).to(torch.bfloat16)
                return buffer.combine(as_input(expert_out), handle=handle)[0]

            idx.copy_((rows * 3 + slots) % 256)
            for _ in range(3):
                forward()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = forward()
            for step in range(12):
                x.neg_()
                if step % 3 == 0:
                    idx.copy_(slots + (step % world_size) * (256 // world_size))
                else:
                    idx.copy_((rows + 39 * slots + 7 * step) % 256)
                    idx[(rows + slots + step) % 5 == 0] = -1
                graph.replay()
                owners = idx // (256 // world_size)
                bias = ((weights + owners) * (idx >= 0)).sum(dim=1, keepdim=True)
                expected = x.float() * (idx >= 0).sum(dim=1, keepdim=True) + bias
                assert torch.equal(out, expected.to(torch.bfloat16)), (tokens, step)
            if rank == 0:
                print(f'Passed {tokens=} {hidden=} {world_size=} {multiple=} {offset=}', flush=True)
    finally:
        buffer.destroy()
        dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--num-processes', type=int, default=2)
    parser.add_argument('--hidden', type=int, default=4096)
    parser.add_argument('--multiple', action='store_true')
    parser.add_argument('--offset', action='store_true')
    args = parser.parse_args()
    torch.multiprocessing.spawn(test, args=(args.num_processes, args.hidden, args.multiple, args.offset),
                                nprocs=args.num_processes)

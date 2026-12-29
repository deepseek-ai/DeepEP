"""Run with torchrun --standalone --nproc-per-node=2 tests/utils/test_ref_dispatch.py."""
import os

import torch
import torch.distributed as dist

from deep_ep.utils.refs import dispatch


def check_dispatch(use_fp8: bool, empty_sender: bool, index_dtype: torch.dtype):
    rank, num_ranks = dist.get_rank(), dist.get_world_size()
    num_experts = 4 * num_ranks
    capacity = 16

    def make_inputs(src):
        # Repeated destinations, a fully masked token, and an invalid expert.
        local = src * 4
        peer = (src + 1) % num_ranks * 4
        ids = torch.tensor([[peer + 2, local, peer + 1], [-1, -1, -1],
                            [local + 3, local + 2, -2], [0, num_experts, 1]], dtype=index_dtype)
        if empty_sender and src == 0:
            ids = ids[:0]
        token_ids = torch.arange(len(ids), dtype=torch.int) + src * capacity
        x = (token_ids[:, None] + torch.arange(256)[None, :]) % 31
        sf = token_ids[:, None].float() + torch.arange(2)[None, :]
        w = token_ids[:, None].float() + torch.arange(3)[None, :] / 4
        return x.to(torch.bfloat16), sf, ids, w, token_ids

    x, sf, ids, w, _ = make_inputs(rank)
    payload = (x.cuda().to(torch.float8_e4m3fn), sf.cuda()) if use_fp8 else x.cuda()
    recv_x, recv_idx, recv_w, recv_src, counts = dispatch(payload, ids.cuda(), w.cuda(), capacity, num_experts)

    # Independently filter each source in token order for this receiver.
    expected, sizes = [], []
    for src in range(num_ranks):
        x, sf, ids, w, token_ids = make_inputs(src)
        local_ids = ids - rank * 4
        valid = (local_ids >= 0) & (local_ids < 4)
        keep = valid.any(dim=1)
        sizes.append(int(keep.sum()))
        expected.append((x[keep], sf[keep], local_ids.masked_fill(~valid, -1)[keep], w[keep], token_ids[keep]))

    x, sf, ids, w, token_ids = [torch.cat(parts) for parts in zip(*expected)]
    if use_fp8:
        recv_x, recv_sf = recv_x
        assert torch.equal(recv_sf.cpu(), sf)
        assert torch.equal(recv_x.view(torch.uint8).cpu(), x.to(torch.float8_e4m3fn).view(torch.uint8))
    else:
        assert torch.equal(recv_x.cpu(), x)
    assert torch.equal(recv_idx.cpu(), ids)
    assert torch.equal(recv_w.cpu(), w)
    assert torch.equal(recv_src.cpu(), token_ids)
    assert counts.tolist() == sizes


if __name__ == '__main__':
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('nccl')
    try:
        for dtype in (torch.int32, torch.int64):
            for fp8 in (False, True):
                for empty in (False, True):
                    check_dispatch(fp8, empty, dtype)
    finally:
        dist.destroy_process_group()

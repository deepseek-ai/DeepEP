"""Eight-GPU payload Sentinel regression with source-ordered random references."""
import argparse
import gc
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import deep_ep
from deep_ep.utils.envs import init_dist


CASES=[
    dict(n=2,h=7168,k=8,mask=False,weights=False,bias=0,mr=False,empty=False),
    dict(n=16,h=7168,k=8,mask=False,weights=False,bias=0,mr=False,empty=False),
    dict(n=64,h=7168,k=8,mask=True,weights=True,bias=2,mr=False,empty=False),
    dict(n=256,h=7168,k=8,mask=False,weights=True,bias=1,mr=False,empty=False),
    dict(n=16,h=7168,k=2,mask=True,weights=True,bias=0,mr=False,empty=True),
    dict(n=16,h=7168,k=6,mask=False,weights=True,bias=2,mr=True,empty=False),
    dict(n=2,h=1024,k=8,mask=False,weights=True,bias=1,mr=False,empty=False),
    dict(n=16,h=7168,k=8,mask='all',weights=True,bias=0,mr=False,empty=False),
]

def decode(payload):
    q,s=payload;n,h=q.shape
    return (q.float().reshape(n,h//128,128)*s.float().reshape(n,h//128,1)).reshape(n,h).to(torch.bfloat16)

@torch.inference_mode()
def worker(rank,args):
    _,_,group=init_dist(rank,8,seed=20261103)
    os.environ['EP_USE_SENTINEL_DISPATCH']='1'
    os.environ['EP_USE_SENTINEL_COMBINE']='1'
    os.environ['EP_USE_COUNTED_OPS']='0'
    os.environ['EP_USE_DOUBLE_BUFFER_DISPATCH']='0'
    os.environ['EP_USE_BARRIERLESS_DISPATCH']='0'
    results=[]
    for ci,c in enumerate(CASES):
        n=0 if c['empty'] and rank%3==0 else c['n'];h=c['h'];k=c['k']
        b=deep_ep.EPBuffer(group,num_max_tokens_per_rank=512,hidden=h,use_fp8_dispatch=True,num_topk=k,
            allow_hybrid_mode=False,allow_multiple_reduction=c['mr'],prefer_overlap_with_compute=False,
            explicitly_destroy=True,num_gpu_timeout_secs=60,num_cpu_timeout_secs=90)
        feature=((torch.arange(n,device='cuda')[:,None]*3+torch.arange(h,device='cuda')[None,:])%13+1).float()/8
        bias0=feature.to(torch.bfloat16) if c['bias'] else None
        bias1=(-feature/2).to(torch.bfloat16) if c['bias']==2 else None
        bias=(bias0,bias1) if c['bias']==2 else bias0
        banks=[];expected=[]
        for phase in range(3):
            phase_bank=[];phase_expected=[]
            for j in range(3):
                gen=torch.Generator(device='cuda').manual_seed(783+ci*1000+phase*100+j*10+rank)
                magnitude=2.0**((torch.arange(h,device='cuda')%9)-4)
                q=(torch.randn((n,h),device='cuda',generator=gen)*magnitude).to(torch.float8_e4m3fn)
                scales=torch.rand((n,h//128),device='cuda',generator=gen)*1.9+0.1
                route=torch.rand((n,256),device='cuda',generator=gen).topk(k,dim=-1,sorted=False).indices
                if c['mask']:
                    masked=torch.ones_like(route,dtype=torch.bool) if c['mask']=='all' else ((torch.arange(n)[:,None]+torch.arange(k)[None,:]+phase+j)%5==0)
                    route[masked]=-1
                w=(torch.arange(k).float()[None,:].expand(n,k)+rank+phase+j+1)/128
                w=w.masked_fill(route<0,0).to('cuda')
                route=route.to(device='cuda',dtype=deep_ep.topk_idx_t)
                original=decode((q,scales))
                value=torch.zeros((n,h),device='cuda',dtype=torch.float32)
                if bias0 is not None:value=value+bias0.float()
                if bias1 is not None:value=value+bias1.float()
                seen=torch.zeros((n,8),device='cuda',dtype=torch.bool)
                counts=torch.zeros(n,device='cuda',dtype=torch.int32)
                first=torch.zeros_like(original);second=torch.zeros_like(original)
                # Match last-occurrence source order and the BF16 two-source bypass.
                for selection in range(k):
                    peer=route[:,selection].long()//32
                    unique=(peer>=0)
                    for later in range(selection+1,k):
                        unique &= route[:,later].long()//32 != peer
                    contribution=(original.float()*(peer.float()[:,None]+1.125)).to(torch.bfloat16)
                    contribution=torch.where(unique[:,None],contribution,0)
                    first=torch.where((unique&(counts==0))[:,None],contribution,first)
                    second=torch.where((unique&(counts==1))[:,None],contribution,second)
                    value=value+contribution.float()
                    seen.scatter_(1,peer.clamp_min(0)[:,None],
                        (seen.gather(1,peer.clamp_min(0)[:,None]).flatten()|unique)[:,None])
                    counts+=unique.int()
                reference=value.to(torch.bfloat16)
                if bias0 is None and bias1 is None:
                    reference=torch.where((counts<=2)[:,None],first+second,reference)
                phase_bank.append((q,scales,route,w));phase_expected.append((reference,w.clone()))
            banks.append(phase_bank);expected.append(phase_expected)
        slots=[tuple(torch.empty_like(x) for x in banks[0][j]) for j in range(3)]
        for j in range(3):
            for dst,src in zip(slots[j],banks[0][j]):dst.copy_(src)
        q=torch.empty((n,h),device='cuda',dtype=torch.float8_e4m3fn)
        sf=torch.ones((n,h//128),device='cuda',dtype=torch.float32)
        route=torch.empty((n,k),device='cuda',dtype=deep_ep.topk_idx_t)
        weights=torch.empty((n,k),device='cuda',dtype=torch.float32)
        def step(j):
            q.copy_(slots[j%3][0]);sf.copy_(slots[j%3][1]);route.copy_(slots[j%3][2]);weights.copy_(slots[j%3][3])
            rx,_,rw,handle,_=b.dispatch(x=(q,sf),topk_idx=route,topk_weights=weights,num_experts=256,
                num_max_tokens_per_rank=c['n'],do_expand=False,do_cpu_sync=False,do_handle_copy=False)
            expert_x=(decode(rx).float()*(rank+1.125)).to(torch.bfloat16)
            out,ow,_=b.combine(x=expert_x,handle=handle,topk_weights=rw if c['weights'] else None,bias=bias)
            return out,ow
        def check(pair,phase,j):
            out,ow=pair;ref,rw=expected[phase][j%3]
            assert torch.equal(out,ref),(ci,rank,phase,j,'payload',float((out.float()-ref.float()).abs().max()) if n else 0)
            if c['weights']:assert torch.equal(ow,rw),(ci,rank,phase,j,'weights')
        for j in range(3):check(step(j),0,j)
        torch.cuda.synchronize();dist.barrier()
        graph=torch.cuda.CUDAGraph();outputs=[]
        with torch.cuda.graph(graph):
            b.barrier(wait_comm_stream=False)
            for j in range(16):outputs.append(step(j))
        for replay in range(args.replays):
            phase=replay%3
            for j in range(3):
                for dst,src in zip(slots[j],banks[phase][j]):dst.copy_(src)
            graph.replay();torch.cuda.synchronize()
            for output_idx,out in enumerate(outputs):check(out,phase,output_idx)
        for j,out in enumerate(outputs):check(out,(args.replays-1)%3,j)
        graph.reset();torch.cuda.synchronize();dist.barrier();b.destroy()
        del outputs,graph,b,slots,banks,expected,q,sf,route,weights
        gc.collect()
        results.append(dict(case=ci,configuration=c,replays=args.replays,pairs_per_rank=3+16*args.replays,passed=True))
        if rank==0:print('PASS',results[-1],flush=True)
    if rank==0 and args.output:
        Path(args.output).write_text(json.dumps(dict(cases=results,ranks=8,
            varying_payloads=True,varying_routes=True,varying_weights=True,varying_scales=True,
            random_signed_payload=True,source_ordered_reference=True,hidden_and_token_dependent_payload=True,
            every_graph_replay_changes_inputs=True,ring=False,cft=False),indent=2)+'\n')
    dist.destroy_process_group()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--replays',type=int,default=32);p.add_argument('--output',default='')
    args=p.parse_args();torch.multiprocessing.spawn(worker,args=(args,),nprocs=8)

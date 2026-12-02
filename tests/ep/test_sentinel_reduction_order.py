import argparse,json,os
from pathlib import Path
import torch
import torch.distributed as dist
import deep_ep
from deep_ep.utils.envs import init_dist
from deep_ep.utils.find_pkgs import find_nccl_root

@torch.inference_mode()
def worker(rank,args):
 _,_,group=init_dist(rank,8,seed=20261104)
 if args.library_root:deep_ep._C.init_jit(args.library_root,find_nccl_root())
 b=deep_ep.EPBuffer(group,num_max_tokens_per_rank=512,hidden=7168,use_fp8_dispatch=True,num_topk=8,
  allow_hybrid_mode=False,allow_multiple_reduction=False,prefer_overlap_with_compute=False,explicitly_destroy=True)
 peers=[0,1,0,2,3,1,4,5]
 last=[r for i,r in enumerate(peers) if r not in peers[i+1:]]
 first=list(dict.fromkeys(peers))
 assert first!=last,(first,last)
 patterns=torch.tensor([[2.0**30,2.0**30,16.0,-0.0],
                        [1.0,1.0,0.0078125,0.0],
                        [1.0,-2.0**30,0.00390625,0.0],
                        [-2.0**30,1.0,-16.0,0.0],
                        [0.0,0.0,0.001953125,0.0],
                        [0.0,0.0,-0.001953125,0.0],
                        [0.0,0.0,0.0,0.0],
                        [0.0,0.0,0.0,0.0]],device='cuda',dtype=torch.bfloat16)
 expected=torch.zeros(4,device='cuda',dtype=torch.float32)
 wrong=torch.zeros(4,device='cuda',dtype=torch.float32)
 for r in last:expected+=patterns[r].float()
 for r in first:wrong+=patterns[r].float()
 expected=expected.to(torch.bfloat16);wrong=wrong.to(torch.bfloat16)
 assert not torch.equal(expected,wrong),(expected,wrong)
 results=[]
 for n,capacity in [(n,n) for n in (1,2,8,15,16,17,64,128,255,256,257,512)]+[(2,512)]:
  q=torch.ones((n,7168),device='cuda',dtype=torch.bfloat16).to(torch.float8_e4m3fn);sf=torch.ones((n,56),device='cuda',dtype=torch.float32)
  route=(torch.tensor(peers,device='cuda')*32+torch.arange(8,device='cuda'))[None,:].expand(n,8).contiguous().to(deep_ep.topk_idx_t)
  weights=torch.ones((n,8),device='cuda',dtype=torch.float32)/8
  for d,c in ((0,0),(1,0),(1,1),(0,1),(1,1),(0,0)):
   os.environ['EP_USE_SENTINEL_DISPATCH']=str(d);os.environ['EP_USE_SENTINEL_COMBINE']=str(c)
   received,idx,w,h,_=b.dispatch(x=(q,sf),topk_idx=route,topk_weights=weights,num_experts=256,
    num_max_tokens_per_rank=capacity,do_expand=False,do_cpu_sync=False,num_sms=64)
   y=patterns[rank].repeat(1792)[None,:].expand(received[0].shape[0],7168).contiguous()
   output,_,_=b.combine(x=y,handle=h,num_sms=64)
   reference=expected.repeat(1792)[None,:].expand(n,7168)
   assert torch.equal(output,reference),('ordered reduction',rank,args.label,n,capacity,d,c,output[0,:4].float().cpu().tolist(),expected.float().cpu().tolist())
   results.append(dict(n=n,capacity=capacity,dispatch_sentinel=d,combine_sentinel=c,passed=True))
  if rank==0:print('ORDER_PASS',args.label,n,capacity,flush=True)
 if rank==0:Path(args.output).write_text(json.dumps(dict(label=args.label,first_occurrence_order=first,last_occurrence_order=last,
  expected_last=expected.float().cpu().tolist(),wrong_first=wrong.float().cpu().tolist(),cases=results,ranks=8,mixed_switches_on_one_persistent_buffer=True),indent=2)+'\n')
 b.destroy();dist.destroy_process_group()

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--library-root');p.add_argument('--label',default='installed');p.add_argument('--output',required=True)
 a=p.parse_args();torch.multiprocessing.spawn(worker,args=(a,),nprocs=8)

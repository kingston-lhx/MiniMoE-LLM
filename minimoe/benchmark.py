import argparse,json,time,statistics,torch
from inference import load
@torch.inference_mode()
def run(m,ids,n,cache):
    def sync():
        if ids.is_cuda: torch.cuda.synchronize(ids.device)
    sync(); start=time.perf_counter(); x=ids; past=None; times=[]
    for _ in range(n):
        r=m(x if past is None else x[:,-1:],past=past,cache=cache); past=r['past']; x=torch.cat((x,r['logits'][:,-1].argmax(-1,keepdim=True)),1); sync(); times.append(time.perf_counter())
    return times[0]-start,(times[-1]-times[0])/(n-1),ids.size(0)*n/(times[-1]-start)
def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',required=True); p.add_argument('--prompt',type=int,default=128); p.add_argument('--tokens',type=int,default=32); p.add_argument('--batch',type=int,default=1); p.add_argument('--repeats',type=int,default=3); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--precision',default='fp32'); p.add_argument('--triton',action='store_true'); a=p.parse_args(); assert a.tokens>1 and a.repeats>0
    torch.manual_seed(42)
    for backend in ['manual','sdpa','flash'] if a.device.startswith('cuda') else ['manual','sdpa']:
        m=load(a.model,a.device,backend,a.precision,a.triton); assert a.prompt+a.tokens<=m.c.context; ids=torch.randint(m.c.vocab_size,(a.batch,a.prompt),device=a.device)
        for cache in [False,True]:
            try:
                run(m,ids,2,cache)
                if ids.is_cuda: torch.cuda.reset_peak_memory_stats(ids.device)
                rows=[run(m,ids,a.tokens,cache) for _ in range(a.repeats)]; v=[statistics.median(x) for x in zip(*rows)]; print(json.dumps(dict(backend=backend,cache=cache,ttft_ms=v[0]*1000,tpot_ms=v[1]*1000,tokens_per_sec=v[2],peak_mib=torch.cuda.max_memory_allocated(ids.device)/2**20 if ids.is_cuda else None)))
            except RuntimeError as e: print(json.dumps(dict(backend=backend,cache=cache,error=str(e))))
        del m
if __name__=='__main__': main()

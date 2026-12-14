import torch
import triton
import triton.language as tl
@triton.jit
def kernel(X,W,Y,D:tl.constexpr,B:tl.constexpr):
    r=tl.program_id(0); i=tl.arange(0,B); x=tl.load(X+r*D+i,i<D,other=0).to(tl.float32); w=tl.load(W+i,i<D,other=0).to(tl.float32)
    y=x*tl.rsqrt(tl.sum(x*x,0)/D+1e-6)*w; tl.store(Y+r*D+i,y,i<D)
def rmsnorm(x,w):
    x=x.contiguous(); w=w.contiguous(); y=torch.empty_like(x); d=x.shape[-1]; kernel[(x.numel()//d,)](x,w,y,d,triton.next_power_of_2(d)); return y

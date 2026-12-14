from dataclasses import dataclass
import torch
from torch import nn
import torch.nn.functional as F

@dataclass
class Config:
    vocab_size:int=8192
    dim:int=512
    layers:int=8
    heads:int=8
    kv_heads:int=2
    hidden:int=1536
    context:int=1024
    experts:int=8
    top_k:int=2
    moe:bool=False
    backend:str='sdpa'
    aux_weight:float=.01
    triton_norm:bool=False
    z_weight:float=.001

class RMSNorm(nn.Module):
    def __init__(self,d):
        super().__init__(); self.weight=nn.Parameter(torch.ones(d)); self.use_triton=False
    def forward(self,x):
        if self.use_triton and x.is_cuda and not torch.is_grad_enabled():
            from minimoe.ops.rmsnorm import rmsnorm
            return rmsnorm(x,self.weight)
        z=x.float(); return (z*torch.rsqrt(z.square().mean(-1,keepdim=True)+1e-6)*self.weight.float()).to(x.dtype)

def rope(x,offset):
    d=x.size(-1); t=torch.arange(offset,offset+x.size(-2),device=x.device,dtype=torch.float32)
    freq=10000**(-torch.arange(0,d,2,device=x.device,dtype=torch.float32)/d)
    a=t[:,None]*freq; c,s=a.cos().to(x.dtype),a.sin().to(x.dtype)
    u,v=x[...,::2],x[...,1::2]; return torch.stack((u*c-v*s,u*s+v*c),-1).flatten(-2)

class Attention(nn.Module):
    def __init__(self,c):
        super().__init__(); self.c=c; self.d=c.dim//c.heads
        self.q=nn.Linear(c.dim,c.dim,bias=False); self.k=nn.Linear(c.dim,c.kv_heads*self.d,bias=False); self.v=nn.Linear(c.dim,c.kv_heads*self.d,bias=False); self.o=nn.Linear(c.dim,c.dim,bias=False)
    def forward(self,x,past=None,cache=False):
        b,t,_=x.shape; c=self.c; off=0 if past is None else past[0].size(-2)
        def shape(z,h): return z.reshape(b,t,h,self.d).transpose(1,2)
        q=rope(shape(self.q(x),c.heads),off); k=rope(shape(self.k(x),c.kv_heads),off); v=shape(self.v(x),c.kv_heads)
        if past is not None: k=torch.cat((past[0],k),-2); v=torch.cat((past[1],v),-2)
        present=(k,v) if cache else None
        mask=None if off==0 or t==1 else torch.arange(k.size(-2),device=x.device)[None,:]<=torch.arange(off,off+t,device=x.device)[:,None]
        causal=off==0 and t>1
        if c.backend=='manual':
            k=k.repeat_interleave(c.heads//c.kv_heads,1); v=v.repeat_interleave(c.heads//c.kv_heads,1)
            a=q@k.transpose(-1,-2)/self.d**.5
            if causal: mask=torch.ones(t,t,device=x.device,dtype=torch.bool).tril()
            if mask is not None: a=a.masked_fill(~mask,float('-inf'))
            y=a.float().softmax(-1).to(q.dtype)@v
        else:
            from torch.nn.attention import sdpa_kernel, SDPBackend
            from contextlib import nullcontext
            ctx=sdpa_kernel(SDPBackend.FLASH_ATTENTION) if c.backend=='flash' else nullcontext()
            with ctx: y=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=causal,enable_gqa=c.heads!=c.kv_heads)
        return self.o(y.transpose(1,2).reshape(b,t,-1)),present

class FFN(nn.Module):
    def __init__(self,d,h):
        super().__init__(); self.g=nn.Linear(d,h,bias=False); self.u=nn.Linear(d,h,bias=False); self.o=nn.Linear(h,d,bias=False)
    def forward(self,x): return self.o(F.silu(self.g(x))*self.u(x))

class MoE(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.router=nn.Linear(c.dim,c.experts,bias=False)
        self.experts=nn.ModuleList(
            FFN(c.dim,c.hidden) for _ in range(c.experts)
        )
        self.k=c.top_k

    def forward(self,x,attention_mask=None):
        flat=x.reshape(-1,x.size(-1))
        valid_indices=None

        if attention_mask is not None:
            assert attention_mask.shape == x.shape[:2]
            valid_indices=torch.where(
                attention_mask.reshape(-1).bool()
            )[0]
            z=flat.index_select(0,valid_indices)
        else:
            z=flat

        if z.size(0)==0:
            zero=x.new_zeros(())
            counts=torch.zeros(
                len(self.experts),
                device=x.device,
                dtype=torch.float32
            )
            return torch.zeros_like(x),zero,zero,counts

        router_logits=self.router(z).float()
        p=router_logits.softmax(-1)
        w,idx=p.topk(self.k,-1)

        if self.k>1:
            w=w/w.sum(-1,keepdim=True)

        out=torch.zeros_like(z)

        for i,e in enumerate(self.experts):
            r,j=torch.where(idx==i)
            val=e(z[r])*w[r,j,None].to(z.dtype)
            out=out.index_add(0,r,val.to(out.dtype))

        counts=F.one_hot(
            idx,len(self.experts)
        ).float().mean((0,1))

        aux=len(self.experts)*(counts*p.mean(0)).sum()

        z_loss=router_logits.logsumexp(-1).square().mean()

        if valid_indices is not None:
            out=torch.zeros_like(flat).index_copy(
                0,valid_indices,out
            )

        return out.reshape_as(x),aux,z_loss,counts.detach()


class Block(nn.Module):
    def __init__(self,c):
        super().__init__(); self.n1=RMSNorm(c.dim); self.n2=RMSNorm(c.dim); self.attn=Attention(c); self.ff=MoE(c) if c.moe else FFN(c.dim,c.hidden)
    def forward(self,x,past,cache,attention_mask=None):
        a,p=self.attn(self.n1(x),past,cache); x=x+a; z=self.n2(x)
        if isinstance(self.ff,MoE): z,aux,z_loss,counts=self.ff(z,attention_mask)
        else: z,aux,z_loss,counts=self.ff(z),x.new_zeros(()),x.new_zeros(()),None
        return x+z,p,aux,z_loss,counts

class LM(nn.Module):
    def __init__(self,c):
        super().__init__(); self.c=c
        assert c.dim%c.heads==0 and c.heads%c.kv_heads==0 and (c.dim//c.heads)%2==0 and 1<=c.top_k<=c.experts
        self.emb=nn.Embedding(c.vocab_size,c.dim); self.blocks=nn.ModuleList(Block(c) for _ in range(c.layers)); self.norm=RMSNorm(c.dim); self.head=nn.Linear(c.dim,c.vocab_size,bias=False); self.head.weight=self.emb.weight
        self.apply(self.init_weights)
        for m in self.modules():
            if isinstance(m,RMSNorm): m.use_triton=c.triton_norm
    @staticmethod
    def init_weights(m):
        if isinstance(m,(nn.Linear,nn.Embedding)): nn.init.normal_(m.weight,std=.02)
    def forward(self,ids,labels=None,past=None,cache=False,attention_mask=None):
        assert ids.size(1)+(0 if past is None else past[0][0].size(-2))<=self.c.context
        x=self.emb(ids); ps=[]; aux=[]; zs=[]; counts=[]
        for i,block in enumerate(self.blocks):
            x,p,a,z,n=block(x,None if past is None else past[i],cache,attention_mask); ps.append(p); aux.append(a); zs.append(z)
            if n is not None: counts.append(n)
        logits=self.head(self.norm(x)); a=torch.stack(aux).mean(); z=torch.stack(zs).mean(); ce=None if labels is None else F.cross_entropy(logits.float().flatten(0,1),labels.flatten(),ignore_index=-100)
        return dict(logits=logits,past=ps if cache else None,ce=ce,loss=None if ce is None else ce+self.c.aux_weight*a+self.c.z_weight*z,aux=a,z_loss=z,counts=counts)

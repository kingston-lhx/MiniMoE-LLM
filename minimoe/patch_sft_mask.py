from pathlib import Path
import shutil

p = Path("model.py")
s = p.read_text()

backup = Path("model_before_sft_mask.py")

if not backup.exists():
    shutil.copy2(p, backup)

start = s.index("class MoE(nn.Module):")
end = s.index("class Block(nn.Module):", start)

new = '''class MoE(nn.Module):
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


'''

s=s[:start]+new+s[end:]

replacements=[
    (
        "def forward(self,x,past,cache):",
        "def forward(self,x,past,cache,attention_mask=None):"
    ),
    (
        "if isinstance(self.ff,MoE): z,aux,z_loss,counts=self.ff(z)",
        "if isinstance(self.ff,MoE): z,aux,z_loss,counts=self.ff(z,attention_mask)"
    ),
    (
        "def forward(self,ids,labels=None,past=None,cache=False):",
        "def forward(self,ids,labels=None,past=None,cache=False,attention_mask=None):"
    ),
    (
        "block(x,None if past is None else past[i],cache)",
        "block(x,None if past is None else past[i],cache,attention_mask)"
    )
]

for old,new in replacements:
    if old in s:
        assert s.count(old)==1,old
        s=s.replace(old,new)
    elif new in s:
        print("Already patched:",new)
    else:
        raise RuntimeError(f"Cannot locate: {old}")

compile(s,str(p),"exec")

p.write_text(s)

print("MoE Padding Router Mask installed successfully.")

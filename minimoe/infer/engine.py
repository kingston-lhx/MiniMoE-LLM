import argparse,torch
from minimoe.models.transformer import LM,Config
from tokenizers import Tokenizer

def load(path,device,backend=None,precision='fp32',triton=False):
    ck=torch.load(path,map_location='cpu',weights_only=True); c=Config(**ck['config']); c.backend=backend or c.backend; c.triton_norm=triton; m=LM(c); m.load_state_dict(ck['model']); return m.to(device=device,dtype={'fp32':torch.float32,'bf16':torch.bfloat16,'fp16':torch.float16}[precision]).eval()
def encode(tok,prompt,chat=False):
    ids=[tok.token_to_id('<bos>')]; return ids+([tok.token_to_id('<user>')]+tok.encode(prompt).ids+[tok.token_to_id('<assistant>')] if chat else tok.encode(prompt).ids)
@torch.inference_mode()
def generate(m,ids,n=64,use_cache=True,temperature=0.,top_k=40,eos=None):
    x=ids; past=None
    for _ in range(min(n,m.c.context-ids.size(1))):
        r=m(x if past is None else x[:,-1:],past=past,cache=use_cache); past=r['past']; l=r['logits'][:,-1].float()
        if temperature>0:
            v,i=(l/temperature).topk(min(top_k,l.size(-1))); token=i.gather(1,torch.multinomial(v.softmax(-1),1))
        else: token=l.argmax(-1,keepdim=True)
        x=torch.cat([x,token],1)
        if eos is not None and (token==eos).all(): break
    return x[:,ids.size(1):]
def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',required=True); p.add_argument('--tokenizer',required=True); p.add_argument('--prompt',required=True); p.add_argument('--chat',action='store_true'); p.add_argument('--tokens',type=int,default=64); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--precision',default='fp32'); a=p.parse_args(); tok=Tokenizer.from_file(a.tokenizer); m=load(a.model,a.device,precision=a.precision); ids=torch.tensor([encode(tok,a.prompt,a.chat)],device=a.device); print(tok.decode(generate(m,ids,a.tokens,eos=tok.token_to_id('<eos>'))[0].tolist()))
if __name__=='__main__': main()

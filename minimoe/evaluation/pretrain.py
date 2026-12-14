import time
from tqdm import tqdm
import argparse,json,math,torch
from torch.utils.data import DataLoader
from minimoe.training.pretrain import Packed
from minimoe.infer.engine import load,encode
from tokenizers import Tokenizer
@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',required=True); p.add_argument('--data',required=True); p.add_argument('--choices'); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--split',default='val'); p.add_argument('--batch',type=int,default=4); p.add_argument('--output'); a=p.parse_args(); m=load(a.model,a.device); total=0.; n=0
    m.eval()
    use_cuda = torch.device(a.device).type == 'cuda'
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()

    loader = DataLoader(
        Packed(a.data, a.split),
        batch_size=a.batch
    )

    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    start = time.perf_counter()

    progress = tqdm(loader, desc='Evaluating')

    for x, y in progress:
        x = x.to(a.device)
        y = y.to(a.device)

        with torch.autocast(
            device_type=torch.device(a.device).type,
            dtype=torch.bfloat16,
            enabled=use_bf16
        ):
            r = m(x, y)

        k = (y != -100).sum().item()
        total += r['ce'].float().item() * k
        n += k

        progress.set_postfix(
            loss=f'{total/n:.4f}'
        )

    if use_cuda:
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    result = {
        'split': a.split,
        'loss': total / n,
        'val_loss': total / n,
        'ppl': math.exp(total / n),
        'tokens': n,
        'parameters': sum(p.numel() for p in m.parameters()),
        'elapsed_seconds': elapsed,
        'tokens_per_sec': n / elapsed,
        'peak_mib': (
            torch.cuda.max_memory_allocated() / 1024**2
            if use_cuda else None
        )
    }
    if a.choices:
        tok=Tokenizer.from_file(a.data+'/tokenizer.json'); correct=0; count=0; skipped=0
        for line in open(a.choices,encoding='utf8'):
            r=json.loads(line); prefix=encode(tok,r['prompt']); scores=[]
            for option in r['choices']:
                answer=tok.encode(option).ids; seq=prefix+answer
                if not answer or len(seq)-1>m.c.context: break
                x=torch.tensor([seq[:-1]],device=a.device); logits=m(x)['logits'][0,len(prefix)-1:].float().log_softmax(-1); scores.append(logits.gather(1,torch.tensor(answer,device=a.device)[:,None]).mean().item())
            if len(scores)!=len(r['choices']): skipped+=1; continue
            correct+=max(range(len(scores)),key=scores.__getitem__)==r['answer']; count+=1
        result.update(accuracy=correct/count if count else None,examples=count,skipped=skipped)
    if a.output:
        from pathlib import Path
        path = Path(a.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2))

    print(json.dumps(result, indent=2))
if __name__=='__main__': main()

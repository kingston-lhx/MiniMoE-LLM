import random
import argparse,json,hashlib,re,unicodedata
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer,models,trainers,pre_tokenizers,decoders
SPECIAL=['<pad>','<bos>','<eos>','<unk>','<user>','<assistant>']
def clean(s): return re.sub(r'\s+',' ',unicodedata.normalize('NFKC',s)).strip()
def rows(path):
    with open(path,encoding='utf8') as f:
        for l in f:
            if l.strip(): yield json.loads(l)
def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',required=True); p.add_argument('--out',required=True); p.add_argument('--tokenizer'); p.add_argument('--vocab',type=int,default=8192); p.add_argument('--context',type=int,default=1024); p.add_argument('--sft',action='store_true'); a=p.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    seen=set(); docs=[]
    for r in rows(a.input):
        s=(clean(r['instruction']),clean(r['output'])) if a.sft else clean(r['text'])
        if not s or (a.sft and not all(s)): continue
        h=hashlib.sha256(json.dumps(s,ensure_ascii=False).encode()).hexdigest()
        if h not in seen: seen.add(h); docs.append(s)
    train=[]; val=[]
    for s in docs:
        h=int(hashlib.sha256(json.dumps(s,ensure_ascii=False).encode()).hexdigest(),16); (val if h%100==0 else train).append(s)
    if not train or not val: raise ValueError('Need enough unique records for nonempty train/validation splits')
    random.Random(42).shuffle(train)
    random.Random(42).shuffle(val)
    print(f'Train documents: {len(train):,}')
    print(f'Val documents: {len(val):,}')
    if a.tokenizer: tok=Tokenizer.from_file(a.tokenizer)
    else:
        if a.sft: raise ValueError('SFT must reuse pretraining tokenizer')
        tok=Tokenizer(models.BPE(unk_token='<unk>')); tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False); tok.decoder=decoders.ByteLevel(); tok.train_from_iterator(train,trainers.BpeTrainer(vocab_size=a.vocab,special_tokens=SPECIAL,initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok.save(str(out/'tokenizer.json')); (out/'meta.json').write_text(json.dumps({'vocab_size':tok.get_vocab_size(),'context':a.context,'sft':a.sft}))
    bos,eos,pad=[tok.token_to_id(t) for t in ['<bos>','<eos>','<pad>']]
    for name,split in [('train',train),('val',val)]:
        xs=[]; ys=[]
        if not a.sft:
            ids=[]
            for s in split: ids.extend([bos]+tok.encode(s).ids+[eos])
            print(f'{name} tokens: {len(ids):,}')
            for i in range(0,len(ids)-a.context,a.context): xs.append(ids[i:i+a.context]); ys.append(ids[i+1:i+a.context+1])
        else:
            for q,r in split:
                prefix=[bos,tok.token_to_id('<user>')]+tok.encode(q).ids+[tok.token_to_id('<assistant>')]; ans=tok.encode(r).ids+[eos]
                if len(prefix)>=a.context or len(prefix)+len(ans)>a.context+1: continue
                seq=prefix+ans; lab=[-100]*len(prefix)+ans; x=seq[:-1]; y=lab[1:]; xs.append(x+[pad]*(a.context-len(x))); ys.append(y+[-100]*(a.context-len(y)))
        if not xs: raise ValueError(f'{name}: no usable samples')
        np.save(out/f'{name}_x.npy',np.asarray(xs,dtype=np.int32)); np.save(out/f'{name}_y.npy',np.asarray(ys,dtype=np.int32)); print(name,len(xs))
if __name__=='__main__': main()

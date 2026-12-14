import os,threading,torch
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,Field
from tokenizers import Tokenizer
from inference import load,encode,generate
app=FastAPI(); lock=threading.Lock(); device=os.getenv('DEVICE','cuda' if torch.cuda.is_available() else 'cpu'); m=load(os.environ['MODEL'],device,precision=os.getenv('PRECISION','fp32')); tok=Tokenizer.from_file(os.environ['TOKENIZER'])
class Request(BaseModel):
    prompt:str
    max_tokens:int=Field(64,ge=1,le=1024)
    chat:bool=True
@app.post('/generate')
def predict(r:Request):
    ids=encode(tok,r.prompt,r.chat)
    if len(ids)+r.max_tokens>m.c.context: raise HTTPException(400,'context limit exceeded')
    with lock: out=generate(m,torch.tensor([ids],device=device),r.max_tokens,eos=tok.token_to_id('<eos>'))
    return {'text':tok.decode(out[0].tolist())}

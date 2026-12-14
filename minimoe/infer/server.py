"""FastAPI inference service for MiniMoE."""

import os
import threading
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from tokenizers import Tokenizer

from minimoe.infer.engine import load, encode, generate


@asynccontextmanager
async def lifespan(app: FastAPI):

    device = os.getenv(
        "DEVICE",
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model_path = os.environ["MODEL"]
    tokenizer_path = os.environ["TOKENIZER"]
    precision = os.getenv("PRECISION", "fp32")

    app.state.device = device

    app.state.model = load(
        model_path,
        device,
        precision=precision
    )

    app.state.tokenizer = Tokenizer.from_file(
        tokenizer_path
    )

    app.state.lock = threading.Lock()

    try:
        yield
    finally:
        del app.state.model
        del app.state.tokenizer
        del app.state.lock
        del app.state.device


app = FastAPI(
    title="MiniMoE Inference API",
    lifespan=lifespan
)


class Request(BaseModel):

    prompt: str

    max_tokens: int = Field(
        default=64,
        ge=1,
        le=1024
    )

    chat: bool = True


@app.get("/health")
def health():

    return {
        "status": "ok",
        "device": app.state.device
    }


@app.post("/generate")
def predict(r: Request):

    model = app.state.model
    tok = app.state.tokenizer
    device = app.state.device

    ids = encode(tok, r.prompt, r.chat)

    if len(ids) + r.max_tokens > model.c.context:

        raise HTTPException(
            status_code=400,
            detail="context limit exceeded"
        )

    with app.state.lock:

        out = generate(
            model,
            torch.tensor([ids], device=device),
            r.max_tokens,
            eos=tok.token_to_id("<eos>")
        )

    return {
        "text": tok.decode(out[0].tolist())
    }

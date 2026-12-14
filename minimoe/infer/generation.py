import time
import torch

from minimoe.infer.sampling import (
    SamplingConfig,
    sample_next_token
)


@torch.inference_mode()
def generate_advanced(
    model,
    input_ids,
    config=None,
    max_new_tokens=128,
    min_new_tokens=0,
    eos_id=None,
    use_cache=True,
    banned_token_ids=None
):

    if config is None:
        config = SamplingConfig(
            temperature=0.8,
            top_k=40,
            top_p=0.9,
            repetition_penalty=1.2,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            no_repeat_ngram_size=0
        )

    assert input_ids.ndim == 2
    assert input_ids.shape[0] == 1
    assert 0 <= min_new_tokens <= max_new_tokens

    model.eval()

    device = input_ids.device

    prompt_length = input_ids.shape[1]

    generated = []
    past = None

    ids = input_ids.clone()

    context = model.c.context

    if not 0 < prompt_length <= context:
        raise ValueError("Invalid prompt length")

    budget = min(
        max_new_tokens,
        context-prompt_length
    )

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    sync()
    start = time.perf_counter()

    first_token_time = None
    finish_reason = "length"

    if budget < max_new_tokens:
        finish_reason = "context_length"

    for step in range(budget):

        if use_cache and past is not None:
            x = ids[:, -1:]
        else:
            x = ids

        result = model(
            x,
            past=past if use_cache else None,
            cache=use_cache
        )

        if use_cache:
            past = result["past"]

        logits = (
            result["logits"][0, -1]
            .float()
            .clone()
        )

        if banned_token_ids:
            logits[banned_token_ids] = float("-inf")

        if eos_id is not None and step < min_new_tokens:
            logits[eos_id] = float("-inf")

        token = sample_next_token(
            logits,
            generated,
            config
        )

        generated.append(token)

        next_token = torch.tensor(
            [[token]],
            device=device,
            dtype=torch.long
        )

        ids = torch.cat(
            [ids, next_token],
            dim=1
        )

        if first_token_time is None:
            sync()
            first_token_time = (
                time.perf_counter()-start
            )

        if eos_id is not None and token == eos_id:
            finish_reason = "eos"
            break

    sync()

    elapsed = time.perf_counter()-start
    count = len(generated)

    decode_seconds = (
        elapsed-first_token_time
        if first_token_time is not None
        else 0
    )

    return {
        "token_ids": generated,
        "prompt_tokens": prompt_length,
        "generated_tokens": count,
        "finish_reason": finish_reason,
        "elapsed_seconds": elapsed,
        "ttft_ms": (
            first_token_time*1000
            if first_token_time is not None
            else None
        ),
        "tpot_ms": (
            decode_seconds*1000/(count-1)
            if count > 1
            else None
        ),
        "decode_tokens_per_sec": (
            (count-1)/decode_seconds
            if count > 1 and decode_seconds > 0
            else None
        ),
        "end_to_end_tokens_per_sec": (
            count/elapsed if elapsed > 0 else 0
        )
    }

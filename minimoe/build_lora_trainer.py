from pathlib import Path

source = Path("train_sft.py")
target = Path("train_lora.py")

s = source.read_text()


def replace(old, new):

    global s

    if s.count(old) != 1:
        raise RuntimeError(
            f"Patch mismatch:\n{old}"
        )

    s = s.replace(old, new, 1)


# 1. 替换 Checkpoint 接口

replace(
'''from checkpoint import (
    atomic_save,
    save_checkpoint,
    load_checkpoint,
    restore_rng_state
)''',

'''from checkpoint import restore_rng_state

from lora_resume import (
    save_checkpoint,
    load_checkpoint
)

from lora import (
    inject_lora,
    parameter_statistics
)

from lora_checkpoint import (
    save_adapter,
    file_sha256
)'''
)


# 2. 增加 LoRA 参数

replace(
'''    a = p.parse_args()''',

'''    p.add_argument(
        "--target",
        choices=[
            "attention",
            "expert",
            "attention_expert"
        ],
        default="attention_expert"
    )

    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=float, default=16)
    p.add_argument("--dropout", type=float, default=0.0)

    p.add_argument(
        "--train_router",
        action="store_true"
    )

    a = p.parse_args()'''
)


# 3. 注入 LoRA

replace(
'''    del ck''',

'''    del ck

    a.base_model_sha256 = file_sha256(a.init)

    lora_config = {
        "target": a.target,
        "rank": a.rank,
        "alpha": a.alpha,
        "dropout": a.dropout,
        "train_router": a.train_router
    }

    names = inject_lora(
        model,
        **lora_config
    )

    trainable_params = [
        param
        for param in model.parameters()
        if param.requires_grad
    ]

    assert trainable_params

    print(json.dumps({
        "lora_config": lora_config,
        "injected_modules": len(names),
        **parameter_statistics(model)
    }), flush=True)'''
)


# 4. Optimizer 仅更新可训练参数

replace(
'''    optimizer = torch.optim.AdamW(
        model.parameters(),''',

'''    optimizer = torch.optim.AdamW(
        trainable_params,'''
)


# 5. 增加断点续训配置检查

replace(
'''            "eval_interval", "data_fingerprint"''',

'''            "eval_interval", "data_fingerprint",
            "target", "rank", "alpha",
            "dropout", "train_router",
            "base_model_sha256"'''
)


# 6. 恢复 DataLoader generator

replace(
'''        restore_rng_state(state["rng"])''',

'''        generator.set_state(
            state["epoch_generator_state"]
        )

        restore_rng_state(state["rng"])'''
)


# 7. 保存 Adapter 而非完整模型

replace(
'''    def save_weights(filename):

        atomic_save({
            "config": asdict(c),
            "model": model.state_dict()
        }, out/filename)''',

'''    def save_weights(filename):

        count = save_adapter(
            model,
            out/filename,
            a.init,
            **lora_config
        )

        print(
            f"Adapter saved: {filename}, "
            f"parameters={count:,}",
            flush=True
        )'''
)


# 8. 只裁剪可训练参数梯度

replace(
'''            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),''',

'''            grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable_params,'''
)


# 9. 调整默认学习率

replace(
'''    p.add_argument("--lr", type=float, default=2e-5)''',

'''    p.add_argument("--lr", type=float, default=2e-4)'''
)


# 10. 使用明确的 Adapter 文件名

s = s.replace(
    '"best.pt"',
    '"best_adapter.pt"'
)

s = s.replace(
    '"model.pt"',
    '"final_adapter.pt"'
)


compile(s, str(target), "exec")

target.write_text(s)

print("LoRA Trainer generated:", target)

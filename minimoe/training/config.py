"""Shared CLI configuration for SFT and LoRA training."""

from minimoe.backends.registry import SUPPORTED_BACKENDS


def add_common_arguments(parser, *, default_lr):

    parser.add_argument("--init", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--out", required=True)

    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=default_lr)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--precision",
        choices=["fp32", "bf16"],
        default="bf16"
    )

    parser.add_argument("--eval_interval", type=int, default=20)
    parser.add_argument("--resume_interval", type=int, default=20)
    parser.add_argument("--keep_checkpoints", type=int, default=1)
    parser.add_argument("--stop_after", type=int, default=0)
    parser.add_argument("--resume")
    parser.add_argument("--deterministic", action="store_true")

    return parser


def validate_common_config(args):

    assert args.epochs > 0
    assert args.batch > 0
    assert args.accum > 0
    assert args.eval_interval > 0
    assert args.resume_interval > 0
    assert args.keep_checkpoints >= 1


def add_lora_arguments(parser):

    parser.add_argument(
        "--target",
        choices=[
            "attention",
            "expert",
            "attention_expert"
        ],
        default="attention_expert"
    )

    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=16)
    parser.add_argument("--dropout", type=float, default=0.0)

    parser.add_argument(
        "--train_router",
        action="store_true"
    )

    parser.add_argument(
        "--moe_backend",
        choices=SUPPORTED_BACKENDS,
        default="loop"
    )

    parser.add_argument("--router_fp32", action="store_true")

    return parser

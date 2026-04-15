"""
Train a minimal BERT encoder on MLM (Masked Language Modeling).

动机/影响面：
- 动机：把“数据准备 → forward → loss → optimizer → checkpoint”最小闭环跑通，方便你在云服务器上直接开始预训练。
- 影响面：输出目录下的 checkpoint 格式（config.json/model.pt/tokenizer_name.txt）将被推理脚本依赖，改动需同步更新。
"""

from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import asdict

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import LineByLineTextDataset, load_tokenizer, mlm_mask_tokens
from .modeling_bert import BertConfig, BertForMaskedLM


def set_seed(seed: int) -> None:
    """
    Seed python/torch for reproducibility.

    Author: @wangziheng07
    动机/影响面：
    - 动机：让你在学习阶段能更稳定地复现实验曲线与排查问题。
    - 影响面：完全确定性会影响吞吐（某些场景），但这里优先可复现性。
    """

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_checkpoint(output_dir: str, model: BertForMaskedLM, config: BertConfig, tokenizer_name: str) -> None:
    """
    Save model weights + config + tokenizer name.

    Author: @wangziheng07
    动机/影响面：
    - 动机：提供简单清晰的 checkpoint 格式，便于推理脚本加载。
    - 影响面：如果你未来改动模型结构，必须同步 bump config 并保持加载逻辑兼容。
    """

    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config.to_dict(), f, ensure_ascii=False, indent=2)
    with open(os.path.join(output_dir, "tokenizer_name.txt"), "w", encoding="utf-8") as f:
        f.write(tokenizer_name)
    torch.save(model.state_dict(), os.path.join(output_dir, "model.pt"))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--train_text", type=str, required=True, help="Path to a UTF-8 text file (one sentence/line).")
    p.add_argument("--output_dir", type=str, required=True, help="Directory to save checkpoints.")
    p.add_argument("--tokenizer", type=str, default="bert-base-uncased", help="HF tokenizer name or local path.")

    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_steps", type=int, default=100)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--mlm_prob", type=float, default=0.15)

    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--seed", type=int, default=42)

    # model size knobs
    p.add_argument("--hidden_size", type=int, default=256)
    p.add_argument("--num_layers", type=int, default=4)
    p.add_argument("--num_heads", type=int, default=4)
    p.add_argument("--intermediate_size", type=int, default=1024)

    return p.parse_args()


def get_device(arg: str) -> torch.device:
    """
    Pick training device.

    Author: @wangziheng07
    动机/影响面：
    - 动机：让脚本在本地/云端都可无脑运行（有 GPU 就用 GPU）。
    - 影响面：不同设备会影响训练速度与数值差异（尤其是混合精度时）。
    """

    if arg == "cpu":
        return torch.device("cpu")
    if arg == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)

    tok_bundle = load_tokenizer(args.tokenizer)
    dataset = LineByLineTextDataset(args.train_text, tok_bundle.tokenizer, max_length=args.max_length)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)

    config = BertConfig(
        vocab_size=tok_bundle.tokenizer.vocab_size,
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_layers,
        num_attention_heads=args.num_heads,
        intermediate_size=args.intermediate_size,
        max_position_embeddings=args.max_length,
        type_vocab_size=getattr(tok_bundle.tokenizer, "type_vocab_size", 2),
        pad_token_id=tok_bundle.pad_token_id,
    )
    model = BertForMaskedLM(config).to(device)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_schedule(step: int) -> float:
        if step < args.warmup_steps:
            return float(step) / max(1, args.warmup_steps)
        return 1.0

    global_step = 0
    optimizer.zero_grad(set_to_none=True)
    pbar = tqdm(total=args.steps, desc=f"train ({device.type})")

    while global_step < args.steps:
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch.get("token_type_ids")
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(device)

            masked = mlm_mask_tokens(
                input_ids=input_ids,
                attention_mask=attention_mask,
                mask_token_id=tok_bundle.mask_token_id,
                vocab_size=config.vocab_size,
                special_token_ids=[tok_bundle.cls_token_id, tok_bundle.sep_token_id, tok_bundle.pad_token_id],
                mlm_probability=args.mlm_prob,
            )
            logits, loss = model(
                input_ids=masked["input_ids"],
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                labels=masked["labels"],
            )
            _ = logits  # keep for clarity; logits used implicitly by loss
            if loss is None:
                raise RuntimeError("loss should not be None when labels are provided")

            (loss / args.grad_accum).backward()

            if (global_step + 1) % args.grad_accum == 0:
                # manual warmup scaling
                scale = lr_schedule(global_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = args.lr * scale
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            global_step += 1
            pbar.update(1)
            pbar.set_postfix(loss=float(loss.detach().cpu()))

            if global_step >= args.steps:
                break

    pbar.close()
    save_checkpoint(args.output_dir, model=model, config=config, tokenizer_name=tok_bundle.tokenizer_name)
    print(f"Saved checkpoint to: {args.output_dir}")


if __name__ == "__main__":
    main()


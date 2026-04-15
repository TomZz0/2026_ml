"""
Fill-mask inference for a trained bert_mini checkpoint.

动机/影响面：
- 动机：用最直观的方式展示 BERT MLM 的推理：句子里放 `[MASK]`，输出 top-k 预测 token。
- 影响面：依赖训练脚本保存的 checkpoint 格式；同时强依赖相同 tokenizer（词表一致性）。
"""

from __future__ import annotations

import argparse
import json
import os

import torch

from .data import load_tokenizer
from .modeling_bert import BertConfig, BertForMaskedLM


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint_dir", type=str, required=True, help="Directory containing model.pt/config.json.")
    p.add_argument("--text", type=str, required=True, help="Input text containing [MASK].")
    p.add_argument("--topk", type=int, default=5)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    return p.parse_args()


def get_device(arg: str) -> torch.device:
    """
    Pick inference device.

    Author: @wangziheng07
    动机/影响面：
    - 动机：让推理在无 GPU 的环境也能直接跑通。
    - 影响面：CPU 推理较慢但结果一致（数值细微差异可忽略）。
    """

    if arg == "cpu":
        return torch.device("cpu")
    if arg == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main() -> None:
    args = parse_args()
    device = get_device(args.device)

    config_path = os.path.join(args.checkpoint_dir, "config.json")
    model_path = os.path.join(args.checkpoint_dir, "model.pt")
    tok_name_path = os.path.join(args.checkpoint_dir, "tokenizer_name.txt")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = BertConfig.from_dict(json.load(f))
    with open(tok_name_path, "r", encoding="utf-8") as f:
        tok_name = f.read().strip()

    tok_bundle = load_tokenizer(tok_name)
    model = BertForMaskedLM(cfg).to(device)
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval()

    enc = tok_bundle.tokenizer(args.text, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    token_type_ids = enc.get("token_type_ids")
    if token_type_ids is not None:
        token_type_ids = token_type_ids.to(device)

    mask_positions = (input_ids[0] == tok_bundle.mask_token_id).nonzero(as_tuple=False).view(-1)
    if mask_positions.numel() == 0:
        raise ValueError("Input text must contain [MASK].")

    with torch.no_grad():
        logits, _ = model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)

    for pos in mask_positions.tolist():
        scores = logits[0, pos]
        probs = torch.softmax(scores, dim=-1)
        topk = torch.topk(probs, k=args.topk)
        ids = topk.indices.tolist()
        ps = topk.values.tolist()
        toks = tok_bundle.tokenizer.convert_ids_to_tokens(ids)

        print(f"MASK position={pos}")
        for t, p in zip(toks, ps):
            print(f"  {t}\t{p:.4f}")


if __name__ == "__main__":
    main()


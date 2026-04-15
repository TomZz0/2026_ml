"""
Data utilities: read text, tokenize, dynamic masking for MLM.

动机/影响面：
- 动机：把“文本 -> token ids -> MLM mask/labels”的关键数据流显式化，便于你理解 BERT 预训练输入输出。
- 影响面：mask 策略（80/10/10）与 labels ignore 约定会直接影响训练 loss 的计算方式与效果。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer


@dataclass
class TokenizerBundle:
    """
    Holds tokenizer and special token ids.

    Author: @wangziheng07
    动机/影响面：
    - 动机：集中管理 tokenizer 与关键 token id，减少训练/推理脚本重复逻辑。
    - 影响面：tokenizer 选择必须与训练和推理一致，否则词表/切分不同导致结果不可用。
    """

    tokenizer_name: str
    tokenizer: any
    mask_token_id: int
    cls_token_id: int
    sep_token_id: int
    pad_token_id: int


def load_tokenizer(tokenizer_name: str) -> TokenizerBundle:
    """
    Load a HuggingFace tokenizer by name.

    Author: @wangziheng07
    动机/影响面：
    - 动机：复用成熟 WordPiece/BPE tokenizer，聚焦于“写 BERT 模型与训练流程”本身。
    - 影响面：需要能下载 tokenizer 资源（或提前缓存）；云服务器无网时需预下载或改成本地 vocab。
    """

    tok = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)
    if tok.mask_token_id is None:
        raise ValueError("Tokenizer must have a [MASK] token.")
    return TokenizerBundle(
        tokenizer_name=tokenizer_name,
        tokenizer=tok,
        mask_token_id=int(tok.mask_token_id),
        cls_token_id=int(tok.cls_token_id),
        sep_token_id=int(tok.sep_token_id),
        pad_token_id=int(tok.pad_token_id),
    )


def mlm_mask_tokens(
    input_ids: torch.LongTensor,
    attention_mask: torch.LongTensor,
    mask_token_id: int,
    vocab_size: int,
    special_token_ids: Optional[List[int]] = None,
    mlm_probability: float = 0.15,
) -> Dict[str, torch.Tensor]:
    """
    Dynamic masking for MLM: 80% [MASK], 10% random, 10% original.

    Author: @wangziheng07
    动机/影响面：
    - 动机：对齐 BERT 论文常用的 masking 策略，让你在训练时观察 loss 如何收敛。
    - 影响面：mask 概率/策略改变会显著影响训练难度与最终效果；labels 使用 -100 忽略未 mask 位置。
    """

    device = input_ids.device
    labels = input_ids.clone()

    # Build mask candidates: only on valid tokens, exclude special tokens.
    probability_matrix = torch.full(labels.shape, mlm_probability, device=device)
    probability_matrix = probability_matrix * attention_mask.to(probability_matrix.dtype)

    if special_token_ids:
        special = torch.zeros_like(input_ids, dtype=torch.bool)
        for tid in special_token_ids:
            special = special | (input_ids == tid)
        probability_matrix = probability_matrix.masked_fill(special, 0.0)

    masked_indices = torch.bernoulli(probability_matrix).bool()
    labels[~masked_indices] = -100

    # 80% replace with [MASK]
    indices_replaced = torch.bernoulli(torch.full(labels.shape, 0.8, device=device)).bool() & masked_indices
    input_ids = input_ids.clone()
    input_ids[indices_replaced] = mask_token_id

    # 10% replace with random token
    indices_random = torch.bernoulli(torch.full(labels.shape, 0.5, device=device)).bool() & masked_indices & ~indices_replaced
    random_words = torch.randint(low=0, high=vocab_size, size=labels.shape, device=device, dtype=torch.long)
    input_ids[indices_random] = random_words[indices_random]

    # 10% keep original (do nothing)
    return {"input_ids": input_ids, "labels": labels}


class LineByLineTextDataset(Dataset):
    """
    Reads a text file line-by-line, tokenizes each line to fixed length.

    Author: @wangziheng07
    动机/影响面：
    - 动机：用最直观的数据集形式让你先跑通完整流程；之后你可替换成更复杂的数据管道（拼接、document-aware 等）。
    - 影响面：逐行样本会较短且分布不均，训练效率/效果有限，但对“学习+验证”非常友好。
    """

    def __init__(self, text_path: str, tokenizer, max_length: int):
        super().__init__()
        self.max_length = max_length
        with open(text_path, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f.readlines()]
        self.lines = [ln for ln in lines if ln]
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.lines)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        enc = self.tokenizer(
            self.lines[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {k: v.squeeze(0) for k, v in enc.items()}


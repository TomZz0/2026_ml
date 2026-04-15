"""
Minimal BERT (encoder-only) implementation for MLM pretraining.

动机/影响面：
- 动机：用尽量少的代码把 BERT 的核心结构（Embedding + Encoder stacks + MLM head）复现出来，方便学习与端到端训练/推理跑通。
- 影响面：仅影响 `bert_mini/` 内部的模型定义与训练/推理脚本调用接口，不依赖外部项目代码。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class BertConfig:
    """
    BERT configuration container.

    Author: @wangziheng07
    动机/影响面：
    - 动机：把模型超参集中管理并可序列化保存，确保训练与推理配置一致。
    - 影响面：训练脚本会保存/加载该配置，变更字段会影响 checkpoint 兼容性。
    """

    vocab_size: int = 30522
    hidden_size: int = 256
    num_hidden_layers: int = 4
    num_attention_heads: int = 4
    intermediate_size: int = 1024
    hidden_act: str = "gelu"
    hidden_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.1
    max_position_embeddings: int = 512
    type_vocab_size: int = 2
    layer_norm_eps: float = 1e-12
    pad_token_id: int = 0

    def to_dict(self) -> dict:
        """
        Serialize config to a dict.

        Author: @wangziheng07
        动机/影响面：
        - 动机：用于 `config.json` 落盘与复现。
        - 影响面：字段名即为持久化格式，修改将影响旧 checkpoint 读取。
        """

        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "BertConfig":
        """
        Build config from dict.

        Author: @wangziheng07
        动机/影响面：
        - 动机：从 checkpoint 的 `config.json` 恢复模型结构。
        - 影响面：缺失字段将使用 dataclass 默认值；多余字段会被忽略前需自行清理调用方输入。
        """

        allowed = {f.name for f in BertConfig.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        filtered = {k: v for k, v in d.items() if k in allowed}
        return BertConfig(**filtered)


def _act_fn(name: str):
    if name == "gelu":
        return F.gelu
    if name == "relu":
        return F.relu
    raise ValueError(f"Unsupported hidden_act={name}")


class BertEmbeddings(nn.Module):
    """
    Token + position + segment embeddings with LayerNorm/dropout.

    Author: @wangziheng07
    动机/影响面：
    - 动机：对齐 BERT 输入表征方式（embedding 相加 + LayerNorm + dropout）。
    - 影响面：输入 id/位置/segment 的约定会影响训练数据准备与推理输入格式。
    """

    def __init__(self, config: BertConfig):
        super().__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.token_type_embeddings = nn.Embedding(config.type_vocab_size, config.hidden_size)

        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(
        self,
        input_ids: torch.LongTensor,
        token_type_ids: Optional[torch.LongTensor] = None,
    ) -> torch.Tensor:
        """
        Build embeddings.

        Author: @wangziheng07
        动机/影响面：
        - 动机：把 position ids 自动生成，减少调用方负担。
        - 影响面：默认 position 从 0 递增，超出 `max_position_embeddings` 会报错。
        """

        bsz, seq_len = input_ids.shape
        if token_type_ids is None:
            token_type_ids = torch.zeros((bsz, seq_len), dtype=torch.long, device=input_ids.device)

        position_ids = torch.arange(seq_len, dtype=torch.long, device=input_ids.device).unsqueeze(0).expand(bsz, -1)

        x = (
            self.word_embeddings(input_ids)
            + self.position_embeddings(position_ids)
            + self.token_type_embeddings(token_type_ids)
        )
        x = self.LayerNorm(x)
        return self.dropout(x)


class BertSelfAttention(nn.Module):
    """
    Multi-head self-attention (scaled dot-product).

    Author: @wangziheng07
    动机/影响面：
    - 动机：复现 encoder 的核心注意力模块，支持 attention mask（padding mask）。
    - 影响面：mask 的形状/语义约定（0=keep, 1=mask 或反之）必须与调用方一致；本实现使用 additive mask（-inf）形式。
    """

    def __init__(self, config: BertConfig):
        super().__init__()
        if config.hidden_size % config.num_attention_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")

        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.all_head_size = self.num_heads * self.head_dim

        self.qkv = nn.Linear(config.hidden_size, 3 * self.all_head_size)
        self.dropout = nn.Dropout(config.attention_probs_dropout_prob)
        self.out = nn.Linear(config.hidden_size, config.hidden_size)

    def _shape(self, x: torch.Tensor, bsz: int, seq_len: int) -> torch.Tensor:
        return x.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    def forward(self, hidden_states: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Self-attention forward.

        Author: @wangziheng07
        动机/影响面：
        - 动机：使用 fused qkv 线性层降低代码复杂度与提升速度。
        - 影响面：attn_mask 期望为形状 (bsz, 1, 1, seq_len) 的 additive mask（masked 位置为 -1e4 或 -inf）。
        """

        bsz, seq_len, _ = hidden_states.shape
        qkv = self.qkv(hidden_states)
        q, k, v = qkv.chunk(3, dim=-1)
        q = self._shape(q, bsz, seq_len)
        k = self._shape(k, bsz, seq_len)
        v = self._shape(v, bsz, seq_len)

        scores = torch.matmul(q, k.transpose(-1, -2)) / (self.head_dim**0.5)
        if attn_mask is not None:
            scores = scores + attn_mask
        probs = F.softmax(scores, dim=-1)
        probs = self.dropout(probs)

        context = torch.matmul(probs, v)  # (bsz, heads, seq, head_dim)
        context = context.transpose(1, 2).contiguous().view(bsz, seq_len, self.all_head_size)
        return self.out(context)


class BertSelfOutput(nn.Module):
    """
    Output projection + residual + layernorm.

    Author: @wangziheng07
    动机/影响面：
    - 动机：对齐 Transformer block 的残差连接结构。
    - 影响面：dropout/LayerNorm 超参会影响训练稳定性与可复现性。
    """

    def __init__(self, config: BertConfig):
        super().__init__()
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(self, hidden_states: torch.Tensor, input_tensor: torch.Tensor) -> torch.Tensor:
        hidden_states = self.dropout(hidden_states)
        return self.LayerNorm(hidden_states + input_tensor)


class BertAttention(nn.Module):
    """
    Attention sub-layer: self-attention + output.

    Author: @wangziheng07
    动机/影响面：
    - 动机：把 attention 与残差规范化封装为单元，便于堆叠 encoder layer。
    - 影响面：内部 mask 语义与 `BertSelfAttention` 一致。
    """

    def __init__(self, config: BertConfig):
        super().__init__()
        self.self = BertSelfAttention(config)
        self.output = BertSelfOutput(config)

    def forward(self, hidden_states: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        attn = self.self(hidden_states, attn_mask=attn_mask)
        return self.output(attn, hidden_states)


class BertIntermediate(nn.Module):
    """
    Feed-forward intermediate layer.

    Author: @wangziheng07
    动机/影响面：
    - 动机：对齐 BERT 的两层 FFN（hidden -> intermediate -> hidden）结构。
    - 影响面：activation 函数选择会影响收敛特性。
    """

    def __init__(self, config: BertConfig):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.intermediate_size)
        self.act = _act_fn(config.hidden_act)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.act(self.dense(hidden_states))


class BertOutput(nn.Module):
    """
    FFN output projection + residual + layernorm.

    Author: @wangziheng07
    动机/影响面：
    - 动机：封装 FFN 的残差结构，和 attention 分支对齐。
    - 影响面：dropout/LayerNorm 与 config 绑定，影响训练表现。
    """

    def __init__(self, config: BertConfig):
        super().__init__()
        self.dense = nn.Linear(config.intermediate_size, config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(self, hidden_states: torch.Tensor, input_tensor: torch.Tensor) -> torch.Tensor:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        return self.LayerNorm(hidden_states + input_tensor)


class BertLayer(nn.Module):
    """
    One encoder layer: attention + ffn.

    Author: @wangziheng07
    动机/影响面：
    - 动机：以标准 Transformer encoder block 形式堆叠。
    - 影响面：层数/维度变更会影响 checkpoint 兼容与训练资源需求。
    """

    def __init__(self, config: BertConfig):
        super().__init__()
        self.attention = BertAttention(config)
        self.intermediate = BertIntermediate(config)
        self.output = BertOutput(config)

    def forward(self, hidden_states: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        hidden_states = self.attention(hidden_states, attn_mask=attn_mask)
        inter = self.intermediate(hidden_states)
        return self.output(inter, hidden_states)


class BertEncoder(nn.Module):
    """
    Stack of encoder layers.

    Author: @wangziheng07
    动机/影响面：
    - 动机：复现 BERT encoder 的 N 层堆叠结构。
    - 影响面：改变层数将影响训练速度、显存以及 checkpoint 结构。
    """

    def __init__(self, config: BertConfig):
        super().__init__()
        self.layers = nn.ModuleList([BertLayer(config) for _ in range(config.num_hidden_layers)])

    def forward(self, hidden_states: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        for layer in self.layers:
            hidden_states = layer(hidden_states, attn_mask=attn_mask)
        return hidden_states


class BertModel(nn.Module):
    """
    BERT base model: embeddings + encoder.

    Author: @wangziheng07
    动机/影响面：
    - 动机：提供 encoder-only 主干输出，供 MLM head 等上层任务复用。
    - 影响面：输入 mask 语义与 `build_attention_mask` 约定绑定。
    """

    def __init__(self, config: BertConfig):
        super().__init__()
        self.config = config
        self.embeddings = BertEmbeddings(config)
        self.encoder = BertEncoder(config)

    @staticmethod
    def build_attention_mask(attention_mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """
        Convert attention_mask (1=keep, 0=pad) to additive mask.

        Author: @wangziheng07
        动机/影响面：
        - 动机：对齐常见 tokenizer 输出的 attention_mask 语义（1 表示有效 token）。
        - 影响面：调用方如果使用相反语义会导致注意力完全错误；务必保持一致。
        """

        # (bsz, seq) -> (bsz, 1, 1, seq), masked positions become large negative.
        mask = (1.0 - attention_mask.to(dtype)).unsqueeze(1).unsqueeze(2) * -1e4
        return mask

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.LongTensor] = None,
    ) -> torch.Tensor:
        if attention_mask is None:
            attention_mask = (input_ids != self.config.pad_token_id).long()
        attn_mask = self.build_attention_mask(attention_mask, dtype=input_ids.dtype if input_ids.is_floating_point() else torch.float32)

        x = self.embeddings(input_ids=input_ids, token_type_ids=token_type_ids)
        return self.encoder(x, attn_mask=attn_mask)


class BertOnlyMLMHead(nn.Module):
    """
    MLM head: transform + decoder (tied weights supported).

    Author: @wangziheng07
    动机/影响面：
    - 动机：复现 BERT MLM head，并支持与 token embedding 共享权重（更接近原始实现）。
    - 影响面：启用权重共享会改变参数数量与训练动态；但通常是期望行为。
    """

    def __init__(self, config: BertConfig, embedding_weight: torch.Tensor):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.act = _act_fn(config.hidden_act)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

        self.decoder = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.decoder.weight = embedding_weight  # weight tying
        self.bias = nn.Parameter(torch.zeros(config.vocab_size))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x = self.dense(hidden_states)
        x = self.act(x)
        x = self.LayerNorm(x)
        logits = self.decoder(x) + self.bias
        return logits


class BertForMaskedLM(nn.Module):
    """
    BERT encoder + MLM head.

    Author: @wangziheng07
    动机/影响面：
    - 动机：提供训练时的 MLM loss 与推理时的 token logits。
    - 影响面：loss 仅对 labels != -100 的位置计算，训练数据准备需遵循该约定。
    """

    def __init__(self, config: BertConfig):
        super().__init__()
        self.config = config
        self.bert = BertModel(config)
        self.cls = BertOnlyMLMHead(config, embedding_weight=self.bert.embeddings.word_embeddings.weight)

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.LongTensor] = None,
        labels: Optional[torch.LongTensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Return (logits, loss).

        Author: @wangziheng07
        动机/影响面：
        - 动机：统一训练/推理接口：训练传 labels 得到 loss；推理不传 labels 直接拿 logits。
        - 影响面：labels 使用 -100 作为 ignore_index，与 PyTorch CrossEntropyLoss 约定一致。
        """

        hidden = self.bert(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        logits = self.cls(hidden)

        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=-100)
        return logits, loss


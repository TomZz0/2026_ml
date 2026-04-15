# bert_mini — 仅编码器的 BERT 复现（MLM 训练 + 推理）

> 动机/影响面：
> - 让你“边学边写”走完 BERT 的完整训练与推理流程（MLM 预训练 → 保存/加载 → fill-mask 推理）。
> - 影响面仅限 `bert_mini/` 目录与根目录 `requirements.txt`，不会改动你未来其它实验代码结构。

## 你说的“只包括编码器的模型”对吗？

是的。经典 BERT 就是 **Transformer Encoder 堆叠**（没有 Decoder）。  
预训练常用任务是 **MLM（Masked Language Modeling）**，有时再加 **NSP**（现在很多实现不再必须）。

本工程实现：
- BERT Encoder（Token/Position/Segment embedding + N 层 encoder layer）
- MLM Head（预测被 mask 的 token）
- 简单的训练脚本 `train_mlm.py`（读文本文件 → tokenize → 动态 mask → 训练 → 保存 checkpoint）
- 推理脚本 `infer_fill_mask.py`（加载 checkpoint，对包含 `[MASK]` 的句子做 top-k 预测）

## 安装

建议在虚拟环境里：

```bash
pip install -r requirements.txt
```

## 准备一点训练数据（纯文本）

你可以先用一个非常小的文本文件验证流程：

```bash
echo "hello world. bert encoder only." > demo.txt
echo "transformers are powerful models for nlp." >> demo.txt
```

如果你希望 **至少 10MB** 的文本（更接近真实预训练的感觉），可以一键生成一个公版小说拼接语料（会覆盖 `demo.txt`）：

```bash
python -m bert_mini.build_demo_corpus --out demo.txt --target_mb 10
```

## 训练（MLM）

```bash
python -m bert_mini.train_mlm ^
  --train_text demo.txt ^
  --output_dir runs/demo ^
  --tokenizer bert-base-uncased ^
  --max_length 64 ^
  --batch_size 16 ^
  --steps 200 ^
  --lr 5e-4
```

训练完成会在 `runs/demo/` 里保存：
- `config.json`：模型超参
- `model.pt`：权重
- `tokenizer_name.txt`：tokenizer 名称（便于推理时一致）

## 推理（fill-mask）

```bash
python -m bert_mini.infer_fill_mask ^
  --checkpoint_dir runs/demo ^
  --text "transformers are [MASK] models for nlp." ^
  --topk 5
```

## 部署到云服务器训练（常见建议）

- 建议 Ubuntu + CUDA（如果有 GPU）
- 先 `git clone` 你的仓库，再 `pip install -r requirements.txt`
- 如果显存不够：
  - 降低 `--batch_size`
  - 降低 `--max_length`
  - 增加 `--grad_accum`（梯度累积）

示例（Linux）：

```bash
python -m bert_mini.train_mlm \
  --train_text /path/to/corpus.txt \
  --output_dir runs/bert_pretrain \
  --tokenizer bert-base-uncased \
  --max_length 128 \
  --batch_size 32 \
  --grad_accum 4 \
  --steps 20000 \
  --lr 3e-4 \
  --device cuda
```


"""
bert_mini package.

动机/影响面：
- 提供一个最小可运行的 BERT(Encoder-only) MLM 训练/推理工程入口，便于 `python -m bert_mini.xxx` 运行。
- 影响面仅限本包内的模块导入方式，不影响仓库其它目录。
"""

from .modeling_bert import BertConfig, BertForMaskedLM  # noqa: F401
"""
bert_mini package.

动机/影响面：
- 提供一个最小可运行的 BERT(Encoder-only) MLM 训练/推理工程入口，便于 `python -m bert_mini.xxx` 运行。
- 影响面仅限本包内的模块导入方式，不影响仓库其它目录。
"""

from .modeling_bert import BertConfig, BertForMaskedLM  # noqa: F401

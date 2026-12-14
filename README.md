# SJTU CS2315 · Lab 5 — LLM Lab

基于 Stanford CS336 Assignment 1（Spring 2026 · v26.0.3），从字节级 BPE 分词到 Transformer 语言模型的训练与评估。

[原版讲义](docs/cs336_assignment1_basics.pdf) · [38 题清单](docs/TASKS.md) · [官方更新记录](docs/CHANGELOG.md)

## 进度与目录

已实现字节级 BPE 分词器、Transformer 语言模型、交叉熵、AdamW、预热与余弦退火、全局梯度裁剪。相关的 46 项官方测试中，45 项通过，1 项预期失败但实际通过（`test_encode_memory_usage`）。数据加载、检查点、完整训练流程与语料实验尚未完成。

| 目录 | 内容 |
| --- | --- |
| [cs336_basics/](cs336_basics/) | BPE 训练、分词器、Transformer 语言模型、损失与优化 |
| [tests/](tests/) | 官方测试、[适配器](tests/adapters.py)、测试样本和参考快照 |
| [docs/](docs/) | 讲义、逐题要求与上游版本记录 |

## 运行测试

使用 Python 3.12 或 3.13 和 [uv](https://docs.astral.sh/uv/)。分词测试依赖 `resource`，请在 Linux 或 WSL 2 的仓库根目录运行。

首次克隆后，在项目根目录运行以下两条命令，补齐两份未随仓库分发的 BPE 测试文件。Git 只将这两个文件写入工作区，当前分支和暂存区保持不变。已有这两份文件时可跳过。单元测试无需完整训练集。

```sh
git fetch --no-tags --depth=1 https://github.com/stanford-cs336/assignment1-basics.git a158843b20107949f1a8d7df1b05cd33b9166712
git -c core.autocrlf=false restore --source=a158843b20107949f1a8d7df1b05cd33b9166712 --worktree -- tests/fixtures/corpus.en tests/fixtures/train-bpe-reference-merges.txt
```

```sh
uv sync --frozen
uv run --frozen pytest -q tests/test_train_bpe.py tests/test_tokenizer.py tests/test_model.py tests/test_nn_utils.py tests/test_optimizer.py
```

以上命令只运行已实现模块的测试。使用 `uv run --frozen pytest -q` 可运行全部 48 项测试，尚未实现的接口会抛出 `NotImplementedError`。

<details>
<summary>正式训练数据 · TinyStories 和 OpenWebText</summary>

下列命令在项目根目录运行，下载 TinyStories 和课程指定的 OpenWebText 样本。完整语料、训练权重和原始日志留在本地或云端工作目录。

```sh
mkdir -p data
cd data

wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt

wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_train.txt.gz
gunzip owt_train.txt.gz
wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_valid.txt.gz
gunzip owt_valid.txt.gz

cd ..
```

</details>

## 来源与变更

沿用 [Stanford 官方起始版本](https://github.com/stanford-cs336/assignment1-basics/tree/a158843b20107949f1a8d7df1b05cd33b9166712) 和 [MIT 许可证](LICENSE)。官方测试用例和参考快照保持原样。课程要求见[讲义第 1–2 页](docs/cs336_assignment1_basics.pdf#page=1)及 [AGENTS.md](AGENTS.md)。

| 代码变更 | 对应内容 |
| --- | --- |
| 新增 [bpe.py](cs336_basics/bpe.py) | 第 03 题，预分词、字节对计数和合并规则训练 |
| 新增 [tokenizer.py](cs336_basics/tokenizer.py) | 第 06 题，编码、流式编码、解码与词表读写 |
| 新增 [transformer.py](cs336_basics/transformer.py) | 第 08–17 题，基础层、RoPE、因果多头注意力、Transformer 块与语言模型 |
| 新增 [optimization.py](cs336_basics/optimization.py) | 第 19、21、23、24 题，交叉熵、AdamW、学习率调度与梯度裁剪 |
| 修改 [adapters.py](tests/adapters.py) | 将分词器、模型、损失与优化器接入官方测试 |

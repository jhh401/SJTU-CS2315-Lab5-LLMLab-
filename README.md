# SJTU CS2315 · Lab 5 — LLM Lab

基于 Stanford CS336 Assignment 1（Spring 2026 · v26.0.3），从字节级 BPE 分词到 Transformer 语言模型的训练与评估。

[原版讲义](docs/cs336_assignment1_basics.pdf) · [38 题清单](docs/TASKS.md) · [官方更新记录](docs/CHANGELOG.md)

## 进度与目录

已实现字节级 BPE 分词器、Transformer 语言模型、损失与优化、数据加载、检查点、训练循环和文本生成。全部 48 项官方测试中，47 项通过，1 项预期失败但实际通过（`test_encode_memory_usage`）。第六章另有 5 项自编测试通过。已用 TinyStories 小样本验证断点续训和文本生成。

| 目录 | 内容 |
| --- | --- |
| [cs336_basics/](cs336_basics/) | 分词器、语言模型、优化器、训练和文本生成入口 |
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
uv run --frozen pytest -q -rxX
```

以上命令同时运行官方测试和第六章自编测试。仅运行官方测试时追加 `--ignore=tests/test_decoding.py`。仅验证文本生成时使用 `uv run --frozen pytest -q tests/test_decoding.py`。

## 训练与恢复

训练集与验证集应使用相同的分词器，分别保存为一维整数数组（`.npy`）或无文件头的小端 uint16 数据（`.bin`）。每个文件至少需要 `context_length + 1` 个 token。以下示例使用词表大小为 512 的小模型，其他词表需调整 `--vocab-size`。

```sh
uv run --frozen python -m cs336_basics.train \
  --train-data data/train.npy --val-data data/val.bin --checkpoint checkpoints/demo.pt \
  --vocab-size 512 --context-length 32 --d-model 64 --d-ff 192 --num-layers 2 --num-heads 4 \
  --batch-size 8 --steps 60 --warmup-iters 5 --cosine-iters 60 --max-lr 0.003 --min-lr 0.0003 \
  --eval-every 10 --eval-batches 5 --save-every 15 --seed 336 --device cpu
```

脚本在检查点旁写入 `demo.pt.jsonl`，记录配置、步数、累计 token 数、耗时、学习率、训练损失、验证损失和困惑度。中断后在原命令末尾加 `--resume`，从最近一次成功保存的检查点继续。`--steps` 表示目标总步数，`--cosine-iters` 表示退火截止步。新实验请换用新路径。完整参数见 `python -m cs336_basics.train --help`。

## 文本生成

使用训练时同一分词器通过 `Tokenizer.save` 保存的词表与合并表。即使词表大小相同，不同分词器的 token ID 也可能对应不同字节。

```sh
uv run --frozen python -m cs336_basics.decoding \
  --checkpoint checkpoints/demo.pt --vocab data/vocab.json --merges data/merges.json \
  --prompt "Once upon a time" --max-new-tokens 64 --temperature 0.8 --top-p 0.9 --seed 336
```

程序从检查点读取模型结构，只用最近一个上下文窗口预测下一个 token。温度为 0 时采用贪心解码，`--top-p 1` 保留完整分布。生成到 `<|endoftext|>` 或达到新增 token 上限即停止。标准输出显示提示和续写，标准错误输出采样数量与停止原因。计数包含采样到的结束标记，正文省略该标记。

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
| 新增 [training.py](cs336_basics/training.py) | 第 25–26 题，内存映射、随机采样、检查点保存与恢复 |
| 新增 [train.py](cs336_basics/train.py) | 第 27 题，训练、定期验证、指标记录与断点续训 |
| 新增 [decoding.py](cs336_basics/decoding.py) | 第 28 题，载入模型、温度缩放、Top-p 采样与文本生成 |
| 新增 [test_decoding.py](tests/test_decoding.py) | 第 28 题的独立测试，覆盖采样分布、上下文窗口与停止条件 |
| 修改 [adapters.py](tests/adapters.py) | 将分词器、模型、优化器、数据加载和检查点接入官方测试 |

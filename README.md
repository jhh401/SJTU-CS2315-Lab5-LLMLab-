# SJTU CS2315 · Lab 5 — LLM Lab

基于 Stanford CS336 Assignment 1（Spring 2026 · v26.0.3），从字节级 BPE 分词到 Transformer 语言模型的训练与评估。

[原版讲义](docs/cs336_assignment1_basics.pdf) · [38 题清单](docs/TASKS.md) · [官方更新记录](docs/CHANGELOG.md)

## 进度与目录

已实现字节级 BPE 分词器、Transformer 语言模型、损失与优化、训练、断点恢复和文本生成。48 项官方测试中，47 项通过，1 项预期失败但实际通过（`test_encode_memory_usage`）。第六章另有 5 项自编测试通过。第七章实验使用单张 RTX 5090，训练数据取自各语料的完整文档前缀，另用完整验证集复核。第 38 题仅报告本机型的改进实验，未在 B200 上复现或提交榜单。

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

## 第二章分词实验

使用下方下载说明中的完整训练集与验证集。仅需 CPU。按文档边界分块，可以直接读取以 .gz 结尾的压缩文件。TinyStories 复用 Python 合并函数。OWT 使用 C++17 合并器以降低索引的内存开销。以下命令适用于小端 Linux 或 WSL，在仓库根目录运行，首次运行使用空的输出目录。

```sh
mkdir -p runs/bpe
g++ -O3 -std=c++17 cs336_basics/bpe_merge.cpp -o runs/bpe/bpe_merge
ts=data/TinyStoriesV2-GPT4
bpe=cs336_basics.tokenizer_experiments
uv run --frozen python -m "$bpe" "$ts-train.txt" runs/bpe/ts --workers 6
uv run --frozen python -m "$bpe" data/owt_train.txt runs/bpe/owt --workers 8 --native runs/bpe/bpe_merge
uv run --frozen python -m "$bpe" runs/bpe/ts runs/bpe/owt --compare "$ts-valid.txt" data/owt_valid.txt
for split in train valid
do
  uv run --frozen python -m "$bpe" "$ts-$split.txt" runs/bpe/ts --encode "$split" --workers 6
  uv run --frozen python -m "$bpe" "data/owt_$split.txt" runs/bpe/owt --encode "$split" --workers 8
done
```

每个输出目录保存一套十六进制 JSON 词表和合并表、训练指标与两个小端 uint16 文件。抽样与吞吐量结果写到 runs/bpe/owt/comparison.json，包含用 OWT 前 9,743 条合并规则构建的 10K 词表对照。第二章 OWT 正式词表为 32,000 项，与第七章的 10,000 项词表分别使用。

## 第三章资源核算

运行 `uv run --frozen python -m cs336_basics.transformer_accounting`，用 PyTorch meta 张量核对五组配置的参数量和前向矩阵乘法计算量。结果写入 `runs/ch3-accounting.csv`，无需 GPU。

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

## 第七章实验

在项目根目录使用上方下载并解压的文本。以下命令会生成两套独立的 10,000 词分词器、短期实验与主训练数据、抽样与完整验证数据。词表只用各自训练文本前 32 MiB 内的完整文档拟合，独立于第 5 题的 32,000 词实验。

```sh
uv run --frozen python -m cs336_basics.prepare_experiment ts \
  --train-text data/TinyStoriesV2-GPT4-train.txt --val-text data/TinyStoriesV2-GPT4-valid.txt
uv run --frozen python -m cs336_basics.prepare_experiment owt \
  --train-text data/owt_train.txt --val-text data/owt_valid.txt
uv run --frozen python -m cs336_basics.prepare_experiment ts --validation-only --val-text data/TinyStoriesV2-GPT4-valid.txt
uv run --frozen python -m cs336_basics.prepare_experiment owt --validation-only --val-text data/owt_valid.txt
```

训练需要支持 BF16 的 CUDA 环境。每条命令独立运行，每组实验使用独立的文件名，请保留已有检查点并避免同名覆盖。学习率搜索末尾包含故意探测数值发散的高学习率，批大小搜索会探测显存上限。模型、优化器状态与日志均写入 `runs/`。在复用本次实验配置时，峰值学习率取 0.003。

```sh
export PYTORCH_ALLOC_CONF=expandable_segments:True
uv run --frozen python -m cs336_basics.experiments sweep
uv run --frozen python -m cs336_basics.experiments batch --lr 0.003
uv run --frozen python -m cs336_basics.experiments ts --lr 0.003
uv run --frozen python -m cs336_basics.experiments owt --lr 0.003
uv run --frozen python -m cs336_basics.experiments ablate --lr 0.003 --steps 2500
uv run --frozen python -m cs336_basics.experiments tied --lr 0.003
uv run --frozen python -m cs336_basics.experiments score
```

主训练为 20,000 步 × 64 序列 × 256 token。消融使用同一批大小，各组计划 2,500 步。每次验证固定抽取 32,768 个目标，`score` 再按不重叠的 256 长度窗口计算三个最终模型的完整验证损失。选用 `ts` 或 `owt` 及对应分词器生成文本。

```sh
ds=ts
uv run --frozen python -m cs336_basics.decoding --device cpu --checkpoint "runs/$ds.pt" \
  --vocab "data/$ds/vocab.json" --merges "data/$ds/merges.json" --prompt "Once upon a time" \
  --max-new-tokens 256 --temperature 0.8 --top-p 0.9 --seed 336
```

## 来源与变更

沿用 [Stanford 官方起始版本](https://github.com/stanford-cs336/assignment1-basics/tree/a158843b20107949f1a8d7df1b05cd33b9166712) 和 [MIT 许可证](LICENSE)。官方测试用例和参考快照保持原样。课程要求见[讲义第 1–2 页](docs/cs336_assignment1_basics.pdf#page=1)及 [AGENTS.md](AGENTS.md)。

| 代码变更 | 对应内容 |
| --- | --- |
| 新增 [bpe.py](cs336_basics/bpe.py) | 第 03 题，预分词、字节对计数和合并规则训练 |
| 新增 [tokenizer_experiments.py](cs336_basics/tokenizer_experiments.py) 和 [bpe_merge.cpp](cs336_basics/bpe_merge.cpp) | 第 04、05、07 题，分块计数、词表训练、压缩率、吞吐量和全量编码 |
| 新增 [tokenizer.py](cs336_basics/tokenizer.py) | 第 06 题，编码、流式编码、解码与词表读写 |
| 新增 [transformer.py](cs336_basics/transformer.py) | 第 08–17 题，基础层、RoPE、因果多头注意力、Transformer 块与语言模型 |
| 新增 [transformer_accounting.py](cs336_basics/transformer_accounting.py) | 第 18 题，参数量、FP32 权重内存与前向 FLOPs 核算 |
| 新增 [optimization.py](cs336_basics/optimization.py) | 第 19、21、23、24 题，交叉熵、AdamW、学习率调度与梯度裁剪 |
| 新增 [training.py](cs336_basics/training.py) | 第 25–26 题，内存映射、随机采样、检查点保存与恢复 |
| 新增 [train.py](cs336_basics/train.py) | 第 27 题，训练、定期验证、指标记录与断点续训 |
| 新增 [decoding.py](cs336_basics/decoding.py) | 第 28 题，载入模型、温度缩放、Top-p 采样与文本生成 |
| 新增 [test_decoding.py](tests/test_decoding.py) | 第 28 题的独立测试，覆盖采样分布、上下文窗口与停止条件 |
| 新增 [prepare_experiment.py](cs336_basics/prepare_experiment.py) 与 [experiments.py](cs336_basics/experiments.py) | 第 29–38 题，构建语料、组织搜索、训练、消融和完整验证 |
| 扩展 [transformer.py](cs336_basics/transformer.py)、[train.py](cs336_basics/train.py) 和 [decoding.py](cs336_basics/decoding.py) | 第 29–38 题，模型变体、混合精度、实验日志与变体检查点读取 |
| 修改 [adapters.py](tests/adapters.py) | 将分词器、模型、优化器、数据加载和检查点接入官方测试 |

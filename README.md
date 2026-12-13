# SJTU CS2315 · Lab 5 — LLM Lab

基于 Stanford CS336 Assignment 1（Spring 2026 · v26.0.3），从字节级 BPE 分词到 Transformer 语言模型的训练与评估。

[原版讲义](docs/cs336_assignment1_basics.pdf) · [38 题清单](docs/TASKS.md) · [官方更新记录](docs/CHANGELOG.md)

## 进度与目录

已搭好项目框架，Linux 环境可识别全部 48 项测试。核心算法和训练实验尚未完成，初始测试会在待实现的接口处抛出 `NotImplementedError`。

| 目录 | 内容 |
| --- | --- |
| [cs336_basics/](cs336_basics/) | 模型与分词器的实现目录，目前包含官方包入口和预分词示例 |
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
uv run --frozen pytest --collect-only -q
uv run --frozen pytest tests/test_train_bpe.py -q
uv run --frozen pytest -q
```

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

沿用 [Stanford 官方起始版本](https://github.com/stanford-cs336/assignment1-basics/tree/a158843b20107949f1a8d7df1b05cd33b9166712) 和 [MIT 许可证](LICENSE)。当前仅整理了仓库结构、文档和忽略规则，官方实现示例与测试脚本保持原样。课程要求见[讲义第 1–2 页](docs/cs336_assignment1_basics.pdf#page=1)及 [AGENTS.md](AGENTS.md)。

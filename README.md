# SJTU CS2315 · Lab 5 — LLM Lab

基于 Stanford CS336 Assignment 1，使用原版 **Spring 2026 · v26.0.3** 讲义和测试，从字节级 BPE 分词开始，逐步构建、训练和评估一个 Transformer 语言模型。

[英文讲义](cs336_assignment1_basics.pdf) · [38 题清单](docs/TASKS.md) · [实验记录规范](experiments/README.md) · [Stanford 起始版本](https://github.com/stanford-cs336/assignment1-basics/tree/a158843b20107949f1a8d7df1b05cd33b9166712)

## 当前进度

已整理官方框架和任务清单。Linux 环境可收集 48 项测试。核心算法、训练与实验尚未完成，测试收集成功仅说明测试可以加载。

| 题号 | 主题 | 验证与交付 |
| --- | --- | --- |
| 01–07 | Unicode 与字节级 BPE | 训练词表、编码与解码、压缩率和吞吐量 |
| 08–18 | Transformer | 基础层、旋转位置编码、因果注意力、整网前向与计算量 |
| 19–24 | 优化 | 交叉熵、AdamW、学习率调度与梯度裁剪 |
| 25–29 | 训练与生成 | 数据加载、检查点恢复、文本采样与实验日志 |
| 30–38 | 模型实验 | TinyStories 调参、结构消融、OpenWebText 对比与自主改进 |

## 运行测试

使用 Python 3.12 或 3.13 和 [uv](https://docs.astral.sh/uv/)。完整测试建议在 Linux 或 WSL 2 运行，分词器测试依赖 Linux 的 `resource` 模块。运行单元测试无需下载完整训练集。

首次克隆本仓库后，先在项目根目录补齐两份 BPE 测试文件。以下命令从 Stanford 固定版本获取缺失的样本，已有文件会保留。

```sh
base=https://raw.githubusercontent.com/stanford-cs336/assignment1-basics/a158843b20107949f1a8d7df1b05cd33b9166712/tests/fixtures
for name in corpus.en train-bpe-reference-merges.txt
do
  if [ ! -f "tests/fixtures/$name" ]; then
    curl -fL "$base/$name" -o "tests/fixtures/$name" || exit 1
  fi
done
```

安装依赖后，先检查测试收集，再运行 BPE 测试和完整测试。

```sh
uv sync --frozen
uv run --frozen pytest --collect-only -q
uv run --frozen pytest tests/test_train_bpe.py -q
uv run --frozen pytest -q
```

初始版本的 [测试适配器](tests/adapters.py) 会抛出 `NotImplementedError`。实现放在 [cs336_basics](cs336_basics/)，适配器负责连接实现与官方测试。

## 目录与变更

| 路径 | 内容 |
| --- | --- |
| [cs336_basics/](cs336_basics/) | 官方包入口和预分词示例，后续实现放在这里 |
| [tests/](tests/) | 官方测试、适配器、样本及参考快照 |
| [docs/TASKS.md](docs/TASKS.md) | 逐题标记讲义页码、要求与验收方式 |
| [configs/](configs/) | 用于复现实验的配置说明 |
| [experiments/](experiments/) | 实验编号、对照条件与结果记录规范 |
| [figures/](figures/) | 报告图表的命名与标注约定 |

本次整理新增项目文档和实验目录，更新 README 与忽略规则。官方 Python 源码、测试脚本和依赖锁文件均保留原样。两份 BPE 测试文本按上文说明在本地准备。后续代码变更按题号列出文件和验证结果。

## 数据准备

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

## 来源

课程框架沿用 [Stanford CS336 Assignment 1](https://github.com/stanford-cs336/assignment1-basics) 的 [MIT 许可证](LICENSE)。实现约束见[讲义第 1–2 页](cs336_assignment1_basics.pdf#page=1)及 [AGENTS.md](AGENTS.md)。

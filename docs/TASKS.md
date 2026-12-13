# CS336 Assignment 1 · 原版 38 题

[项目首页](../README.md) · [英文讲义](../cs336_assignment1_basics.pdf) · [实验记录规范](../experiments/README.md)

题号按 PDF 中 Problem 出现的顺序编排。英文名可在讲义中搜索。分值取自 v26.0.3 题框，校内计分和提交以老师通知为准。完成实现、验证并填好对应报告后，将 `[ ]` 改为 `[x]`。

## 第 2 章　文本、BPE 与分词实验

- [ ] **01 · `unicode1`**　[第 3–4 页](../cs336_assignment1_basics.pdf#page=3) · 1 分

  观察 chr(0) 的字符含义、交互式表示和打印结果，以及它在字符串中的表现。

  (a) 字符身份，(b) 两种显示，(c) 放入文本后的观察。每项一句。

- [ ] **02 · `unicode2`**　[第 4–5 页](../cs336_assignment1_basics.pdf#page=4) · 3 分

  比较 UTF-8、UTF-16 与 UTF-32，阅读题中错误的解码函数。

  (a) 编码选择理由，(b) 反例与解释，(c) 无法解码的两字节序列及原因。

- [ ] **03 · `train_bpe`**　[第 9 页](../cs336_assignment1_basics.pdf#page=9) · 15 分

  编写字节级 BPE 训练器，核对词表上限、特殊标记边界和合并顺序。

  run_train_bpe · test_train_bpe.py 三项，含 1.5 秒速度门槛。

- [ ] **04 · `train_bpe_tinystories`**　[第 9–10 页](../cs336_assignment1_basics.pdf#page=9) · 2 分

  在 TinyStories 上训练 10,000 词表，保存词表与合并表。

  (a) 耗时、内存、最长 token 与解释，(b) 性能分析及耗时最多的阶段。CPU 限额 30 分钟、30 GB。

- [ ] **05 · `train_bpe_expts_owt`**　[第 10 页](../cs336_assignment1_basics.pdf#page=10) · 2 分

  在指定的 OpenWebText 样本上训练 32,000 词表，保存词表与合并表。

  (a) 最长 token 及解释，(b) 对比两套分词器。CPU 限额 12 小时、100 GB。

- [ ] **06 · `tokenizer`**　[第 11–12 页](../cs336_assignment1_basics.pdf#page=11) · 15 分

  实现分词器的构造、文件加载、编码、流式编码、解码与特殊标记支持。

  get_tokenizer · test_tokenizer.py，检查参考 ID、往返、重叠标记与内存测试。

- [ ] **07 · `tokenizer_experiments`**　[第 12–13 页](../cs336_assignment1_basics.pdf#page=12) · 4 分

  用两套词表各抽 10 篇文档做比较，再编码两套 train 和 valid。

  (a) bytes/token，(b) 跨语料压缩率，(c) bytes/s 与 825 GB 耗时估计，(d) 四份数组及 uint16 理由。

## 第 3 章　Transformer 语言模型

- [ ] **08 · `linear`**　[第 18 页](../cs336_assignment1_basics.pdf#page=18) · 1 分

  实现无偏置线性层，检查初始化与多维输入。

  run_linear · test_linear

- [ ] **09 · `embedding`**　[第 18–19 页](../cs336_assignment1_basics.pdf#page=18) · 1 分

  实现 token 嵌入，检查初始化与输出维度。

  run_embedding · test_embedding

- [ ] **10 · `rmsnorm`**　[第 20 页](../cs336_assignment1_basics.pdf#page=20) · 1 分

  实现 RMSNorm，检查计算精度和输出类型。

  run_rmsnorm · test_rmsnorm

- [ ] **11 · `positionwise_feedforward`**　[第 22 页](../cs336_assignment1_basics.pdf#page=22) · 2 分

  实现 SiLU 和 SwiGLU 前馈层。

  run_silu、run_swiglu · test_silu_matches_pytorch、test_swiglu

- [ ] **12 · `rope`**　[第 23 页](../cs336_assignment1_basics.pdf#page=23) · 2 分

  实现旋转位置编码，检查位置索引与批维度。

  run_rope · test_rope

- [ ] **13 · `softmax`**　[第 24 页](../cs336_assignment1_basics.pdf#page=24) · 1 分

  实现可指定维度且数值稳定的 softmax。

  run_softmax · test_nn_utils.py

- [ ] **14 · `scaled_dot_product_attention`**　[第 24–25 页](../cs336_assignment1_basics.pdf#page=24) · 5 分

  实现带可选掩码的缩放点积注意力。

  run_scaled_dot_product_attention · 普通和 4D 两个测试

- [ ] **15 · `multihead_self_attention`**　[第 25–26 页](../cs336_assignment1_basics.pdf#page=25) · 5 分

  完成因果多头自注意力，对照带和不带 RoPE 的接口。

  run_multihead_self_attention、run_multihead_self_attention_with_rope · 两项测试

- [ ] **16 · `transformer_block`**　[第 26 页](../cs336_assignment1_basics.pdf#page=26) · 3 分

  组合预归一化 Transformer 块。

  run_transformer_block · test_transformer_block

- [ ] **17 · `transformer_lm`**　[第 26–27 页](../cs336_assignment1_basics.pdf#page=26) · 3 分

  完成从 token ID 到词表分数的整网前向。

  run_transformer_lm · 完整输入和截短输入两项测试

- [ ] **18 · `transformer_accounting`**　[第 27–28 页](../cs336_assignment1_basics.pdf#page=27) · 5 分

  按讲义指定的 GPT-2 尺寸计算资源开销。

  (a) XL 参数与内存，(b) 矩阵乘与 FLOPs，(c) 主要开销，(d) 小中大模型占比，(e) 16,384 上下文对比。

## 第 4 章　损失与优化

- [ ] **19 · `cross_entropy`**　[第 29 页](../cs336_assignment1_basics.pdf#page=29) · 1 分

  实现数值稳定的交叉熵损失。

  run_cross_entropy · test_cross_entropy

- [ ] **20 · `learning_rate_tuning`**　[第 31 页](../cs336_assignment1_basics.pdf#page=31) · 1 分

  运行讲义 SGD 示例，另外比较 10、100、1000 三档学习率各 10 步。

  记录损失变化及收敛或发散情况。与第 30 题的整网训练区分。

- [ ] **21 · `adamw`**　[第 32 页](../cs336_assignment1_basics.pdf#page=32) · 2 分

  按当前讲义版本实现 AdamW，核对优化器状态。

  get_adamw_cls · test_adamw

- [ ] **22 · `adamw_accounting`**　[第 32–33 页](../cs336_assignment1_basics.pdf#page=32) · 2 分

  分解 FP32 训练的内存与计算成本。

  (a) 四类内存和总量，(b) XL 在 80 GB 下的 batch 上限，(c) 单步 FLOPs，(d) 按题设 H100 和 MFU 估时。

- [ ] **23 · `learning_rate_schedule`**　[第 33–34 页](../cs336_assignment1_basics.pdf#page=33) · 1 分

  实现预热与余弦学习率调度，核对区间边界。

  run_get_lr_cosine_schedule · test_get_lr_cosine_schedule

- [ ] **24 · `gradient_clipping`**　[第 34 页](../cs336_assignment1_basics.pdf#page=34) · 1 分

  实现全局梯度范数裁剪。

  run_gradient_clipping · test_gradient_clipping

## 第 5 章　训练流程

- [ ] **25 · `data_loading`**　[第 34–35 页](../cs336_assignment1_basics.pdf#page=34) · 2 分

  从数组采样模型输入与下一 token 目标。

  run_get_batch · test_data.py

- [ ] **26 · `checkpointing`**　[第 36 页](../cs336_assignment1_basics.pdf#page=36) · 1 分

  保存和恢复模型、优化器及迭代步数。

  run_save_checkpoint、run_load_checkpoint · test_serialization.py

- [ ] **27 · `training_together`**　[第 36–37 页](../cs336_assignment1_basics.pdf#page=36) · 4 分

  提供可配置训练入口，支持大数组映射、检查点和定期验证。

  记录调用方法、配置、训练与验证日志、恢复训练的检查结果。

## 第 6 章　文本生成

- [ ] **28 · `decoding`**　[第 38 页](../cs336_assignment1_basics.pdf#page=38) · 3 分

  实现按提示生成文本，支持终止标记、最大长度、温度和 top-p。

  记录调用方法、采样设置、停止原因和样例。

## 第 7 章　训练实验与消融

- [ ] **29 · `experiment_log`**　[第 38–39 页](../cs336_assignment1_basics.pdf#page=38) · 3 分

  建立实验日志，按更新步数和实际耗时跟踪损失。

  保留日志实现位置、每次尝试的配置、原始指标和两种横轴的学习曲线。

- [ ] **30 · `learning_rate`**　[第 40–41 页](../cs336_assignment1_basics.pdf#page=40) · 3 分

  在 TinyStories 搜索学习率，保留至少一条发散曲线。

  (a) 搜索策略、各组最终损失和曲线，标准验证损失目标 ≤ 1.45，(b) 最佳学习率与稳定边界分析。

- [ ] **31 · `batch_size_experiment`**　[第 41 页](../cs336_assignment1_basics.pdf#page=41) · 1 分

  从 batch 1 到显存上限，包含多个中间值，关注 64 和 128，必要时重调学习率。

  对比曲线和训练表现，注明实际能运行的范围。

- [ ] **32 · `generate`**　[第 42 页](../cs336_assignment1_basics.pdf#page=42) · 1 分

  使用训练后的检查点生成至少 256 个 token，遇首个结束标记可提前停止。

  原始文本、流畅度评价及至少两个影响因素。

- [ ] **33 · `layer_norm_ablation`**　[第 42 页](../cs336_assignment1_basics.pdf#page=42) · 1 分

  移除全部 RMSNorm，在原最佳学习率及更低学习率下训练。

  两组学习曲线与稳定性分析。

- [ ] **34 · `pre_norm_ablation`**　[第 43 页](../cs336_assignment1_basics.pdf#page=43) · 1 分

  实现并训练 post-norm 版本。

  与 pre-norm 基线对比学习曲线。

- [ ] **35 · `no_pos_emb`**　[第 43 页](../cs336_assignment1_basics.pdf#page=43) · 1 分

  训练无位置编码版本。

  RoPE 与 NoPE 学习曲线对比。

- [ ] **36 · `swiglu_ablation`**　[第 43–44 页](../cs336_assignment1_basics.pdf#page=43) · 1 分

  在参数量接近时比较 SwiGLU 和非门控 SiLU。

  记录各自隐藏维度与参数量，绘图并分析差异。

- [ ] **37 · `main_experiment`**　[第 45 页](../cs336_assignment1_basics.pdf#page=45) · 2 分

  按 TinyStories 相同架构和迭代次数在 OWT 训练。

  学习曲线、损失可比性、同规格生成样例及质量差异原因。

- [ ] **38 · `leaderboard`**　[第 45–46 页](../cs336_assignment1_basics.pdf#page=45) · 6 分

  单列自主改进任务，区分本地实验和官方榜单条件。

  限指定 OWT 训练集、单 B200 最多 45 分钟。记录改动、验证损失、时间曲线和 5.0 基线对比。外部提交另行处理。

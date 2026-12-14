# MiniMoE-LLM

基于 PyTorch 从零实现的混合专家语言模型，涵盖 Transformer 架构、MoE 预训练、SFT、LoRA、Triton 算子优化及自回归推理。项目重点研究稀疏专家网络的模型效果、训练效率和数值稳定性。

## 一、核心成果

- 实现 160.47M 参数的 MoE 模型，完成约 10 亿 Token 的中英文预训练。
- 相比近似激活参数量匹配的 Dense 模型，测试集 PPL 降低 **12.98%**。
- 自定义 Triton Grouped GEMM 前向及反向算子，使完整 LoRA 训练吞吐量达到 Loop 后端的 **3.55 倍**，累计训练步骤耗时降低约 **71.83%**。
- 通过固定路由对照实验分析 BF16 数值误差，引入 FP32 Router 改善路由稳定性。
- 实现 KV Cache、Adapter 合并、确定性断点恢复及 313 项自动化测试。

## 二、技术栈

PyTorch、Triton、CUDA、Hugging Face Datasets、Tokenizers、NumPy、SQLite、FastAPI、Pytest、GitHub Actions。

## 三、模型架构

采用 Decoder-only Transformer，实现 RMSNorm、RoPE、GQA、SwiGLU、SDPA 和稀疏 MoE。

```mermaid
flowchart TD
    A[输入 Token] --> B[Token Embedding]
    B --> C[RMSNorm]
    C --> D[RoPE + GQA]
    D --> E[残差连接]
    B --> E
    E --> F[RMSNorm]
    F --> G[Top-K Router]
    G --> H[SwiGLU Experts]
    H --> I[加权聚合]
    I --> J[残差连接]
    E --> J
    J --> K[Final RMSNorm]
    K --> L[LM Head]
```

图中注意力与 MoE 模块重复 8 层。

| 参数 | 配置 |
|---|---:|
| 词表大小 | 8192 |
| 隐藏层维度 | 512 |
| Transformer 层数 | 8 |
| Attention Heads | 8 |
| KV Heads | 2 |
| FFN 隐藏维度 | 1536 |
| 上下文长度 | 1024 |
| 专家数量 | 8 |
| Top-K | 2 |
| 总参数量 | 160.47M |
| 近似激活参数量 | 47.23M |
| Auxiliary Loss 权重 | 0.01 |
| Z-loss 权重 | 0.001 |

Router 为每个 Token 选择 Top-K 专家，并对专家输出加权聚合。训练目标由语言模型交叉熵、专家负载均衡损失和 Router Z-loss 组成：

$$
\mathcal{L}=\mathcal{L}_{CE}+\lambda_{aux}\mathcal{L}_{aux}+\lambda_z\mathcal{L}_z
$$

## 四、数据工程

### 4.1 预训练数据

使用 SkyPile-150B 和 FineWeb-Edu 构建约 60:40 的中英文混合语料。实现 BPE Tokenizer、流式处理、基于 SQLite 和哈希的文档级精确去重、uint16 分片存储、数据构建断点恢复与崩溃一致性检查。

| 数据集 | Token 数量 |
|---|---:|
| 预训练训练集 | 999,999,488 |
| 预训练验证集 | 999,424 |
| 独立测试集 | 9,998,336 |

### 4.2 SFT 数据

使用 COIG-CQIA 和 UltraChat-200k 构建中英文指令微调数据。支持多轮对话、Assistant-only Loss Mask、Mmap 预分词存储、动态 Padding 和长度分桶采样，训练集 Padding 比例约为 2.67%。

| 数据集 | 样本数 |
|---|---:|
| 训练集 | 36,919 |
| 验证集 | 844 |
| 测试集 | 867 |

## 五、预训练实验

三个模型使用相同训练数据及训练预算：30,518 步，Batch Size 8，梯度累积 4，学习率 3e-4，BF16，Seed 42。

| 模型 | 总参数量 | 激活参数量 | Test PPL ↓ |
|---|---:|---:|---:|
| Dense | 28.32M | 28.32M | 26.2567 |
| Active-matched Dense | 47.19M | 47.19M | 24.1912 |
| MoE | 160.47M | 47.23M | **21.0513** |

![模型架构对比](assets/figures/architecture_comparison.png)

在近似相同激活参数量下，MoE 测试集 PPL 降低 12.98%。此外开展了 Top-1/2/4、Auxiliary Loss 权重及 Z-loss 权重的消融实验。

## 六、监督微调与参数高效微调

实现全参数 SFT 及 Attention、Expert LoRA，并支持可选 Router 参数训练。LoRA 支持基础权重冻结、Adapter 独立保存与加载、权重合并与解除合并。

| 方法 | 可训练参数量 | SFT Test PPL ↓ | Pretrain Test PPL ↓ |
|---|---:|---:|---:|
| Base Model | — | 20.4190 | 21.0513 |
| Full SFT | 160.47M | **6.6027** | 24.6074 |
| Attention R8 | 0.213M | 9.3746 | 22.8397 |
| Attention R16 | 0.426M | 9.0323 | 23.0889 |
| Attention + Expert R8 | 3.359M | 7.7902 | 23.6164 |
| Attention + Expert R16 | 6.717M | 7.5274 | 23.9011 |
| Attention + Expert + Router R16 | 6.750M | 7.5196 | 24.0166 |

![SFT 与 LoRA 对比](assets/figures/sft_lora_comparison.png)

![LoRA 参数效率](assets/figures/lora_tradeoff.png)

实验体现了可训练参数量、下游语言建模效果与预训练能力保持之间的权衡。

## 七、MoE 训练性能优化

### 7.1 三种执行后端

- **Loop MoE：** 逐专家筛选 Token、计算并聚合，作为参考实现。
- **Batched MoE：** 将专家输入 Padding 后执行批量矩阵乘法，减少 Python 循环及 Kernel Launch 开销。
- **Grouped GEMM：** 基于专家索引排序、Token Count 和 Offset 构建分组布局，使用 Triton 处理不同专家的 Token 数量，减少 Padding 计算。实现自定义前向、输入梯度及权重梯度计算，采用 FP32 累加和 Index Add 聚合。

```mermaid
flowchart LR
    A[Hidden States] --> B[Top-K Routing]
    B --> C[Expert Sorting]
    C --> D[Grouped Dispatch]
    D --> E[Grouped GEMM]
    E --> F[SwiGLU]
    F --> G[Grouped GEMM]
    G --> H[Weighted Aggregation]
```

### 7.2 短期性能测试

RTX 4090D，Attention + Expert LoRA R8，FP32 Router，20 步 Benchmark。

| Backend | 吞吐量（Tokens/s） | 相对加速 |
|---|---:|---:|
| Loop | 15,725 | 1.00× |
| Batched | 42,133 | 2.68× |
| Grouped GEMM | **56,937** | **3.62×** |

![Backend 吞吐量](assets/figures/backend_throughput.png)

### 7.3 完整训练验证

使用相同初始化、数据、超参数及随机种子，对 Loop 和 Grouped GEMM 分别执行完整 2308 步 Attention + Expert LoRA R8 训练，两者均使用 FP32 Router。

| 指标 | Loop | Grouped GEMM |
|---|---:|---:|
| 训练步数 | 2308 | 2308 |
| 吞吐量（Tokens/s） | 15,476 | **54,944** |
| 累计训练步骤耗时（min） | 48.85 | **13.76** |
| 峰值显存（MiB） | 5038.84 | 5185.28 |
| Validation PPL | 7.2843 | 7.2841 |
| SFT Test PPL | 7.7897 | 7.7911 |
| Pretrain Test PPL | 23.6106 | 23.6124 |

![完整训练吞吐量](assets/figures/full_training_throughput.png)

![训练耗时](assets/figures/training_efficiency.png)

![优化前后模型效果](assets/figures/backend_model_quality.png)

完整训练吞吐量达到 3.55 倍，累计训练步骤耗时降低约 71.83%，峰值显存增加约 2.91%。SFT Test PPL 相对差异约 0.0174%，在本次实验中未观察到明显 PPL 劣化。累计训练步骤耗时不等于端到端墙钟时间。

### 7.4 Profiler 分析

| 指标 | 降低比例 |
|---|---:|
| Profiler 统计 CPU 时间 | 71.88% |
| Backward CPU 时间 | 73.27% |
| cudaLaunchKernel 调用次数 | 61.92% |

![Profiler 分析](assets/figures/profiler_analysis.png)

Profiler 的累计事件时间不等同于实际墙钟时间或 GPU 利用率。

## 八、BF16 数值稳定性

BF16 舍入误差可能改变分数接近的专家的 Top-K 排序。通过固定专家索引与固定路由权重对照实验，分析路由变化对梯度和参数更新误差的影响。使用 FP32 Router，在关闭路由线性计算的 BF16 autocast 后计算 FP32 logits，以缓解该问题。

| Router 精度 | 参数更新相对 L2 误差 |
|---|---:|
| BF16 Router | 0.173856 |
| FP32 Router | 0.085296 |

![Router 数值稳定性](assets/figures/router_stability.png)

在对应的正确性测试中，相对误差降低约 50.94%。这并不意味着所有低精度计算路径均可实现逐位一致。

## 九、推理系统

实现 KV Cache 增量解码、Greedy / Temperature / Top-K / Top-P Sampling、重复惩罚、频率与存在惩罚、No-repeat N-gram、LoRA 权重合并、FastAPI 推理服务，以及 TTFT、TPOT 和生成吞吐量统计。

## 十、训练可靠性与测试

实现模型及 Adapter 参数、优化器、学习率调度器、随机数状态和数据加载位置的 Checkpoint 保存与恢复。支持原子文件写入与 Checkpoint 轮转。

| 测试项目 | 结果 |
|---|---|
| 测试总数 | 313 |
| 完整 GPU 环境 | 311 Passed / 2 XFailed |
| 独立 CPU 环境 | 136 Passed / 177 Skipped |
| SFT / LoRA 确定性断点恢复 | 6/6 Passed |
| SIGKILL 数据崩溃恢复 | 3/3 Passed |

确定性测试在 FP32 Loop MoE、单进程确定性数据加载配置下实现模型或 Adapter 参数、优化器状态、调度器状态、训练轨迹及 DataLoader Generator 状态一致。两项 XFAIL 对应未采用 FP32 Router 的已知 BF16 路由敏感性问题。

## 十一、项目结构

```text
MiniMoE-LLM/
├── minimoe/
│   ├── models/          # Transformer 与 MoE
│   ├── ops/             # Triton 算子与 Token Dispatch
│   ├── backends/        # MoE 执行后端
│   ├── training/        # Pretrain / SFT / LoRA
│   ├── peft/            # 参数高效微调
│   ├── data_pipeline/   # 数据处理与存储
│   ├── infer/           # 推理与部署
│   ├── evaluation/      # 模型评测
│   ├── utils/           # Checkpoint 工具
│   └── configs/         # 模型架构配置
├── tests/               # 自动化测试
├── assets/figures/      # 实验图表
├── scripts/             # 辅助脚本
├── docs/                # 技术文档
├── .github/workflows/   # CPU CI
└── requirements*.txt    # 依赖配置
```

## 十二、环境与运行

### 12.1 实验环境

| 组件 | 配置 |
|---|---|
| GPU | NVIDIA RTX 4090D 24GB |
| Python | 3.12.3 |
| PyTorch | 2.5.1 |
| CUDA | 12.4 |
| Triton | 3.1.0 |

### 12.2 依赖安装

GPU 训练与开发环境：

```bash
pip install -r requirements-dev.txt
```

独立 CPU 测试环境（建议使用新的虚拟环境）：

```bash
pip install -r requirements-cpu.txt
python -m pytest -q
```

CPU 测试使用微型模型和合成数据，不需要历史权重或大型训练数据集。

### 12.3 训练入口

```bash
python -m minimoe.training.pretrain --help
python -m minimoe.training.sft --help
python -m minimoe.training.lora --help
```

### 12.4 推理与评测入口

```bash
python -m minimoe.infer.chat --help
python -m minimoe.infer.export --help
python -m minimoe.evaluation.pretrain --help
python -m minimoe.evaluation.sft --help
```

### 12.5 自动化测试与绘图

```bash
python -m pytest -q
python scripts/plot_results.py
```

绘图脚本使用历史实验汇总数值，输出 PNG 和 SVG 至 `assets/figures/`。

## 十三、实验局限

- 模型规模为 160M 级别，主要用于架构研究、后训练及算子优化，生成质量有限。
- 性能数据来自单张 RTX 4090D，完整训练对比基于单一随机种子，不代表其他模型或硬件的普遍加速比例。
- PPL 改善不等同于通用问答、事实准确性或数学推理能力改善。
- 精确去重不保证消除所有近重复样本或数据污染。
- 严格确定性恢复结论仅适用于已验证的 FP32 Loop MoE 配置，不推广至 BF16 Grouped GEMM、多 Worker 或分布式训练。
- 大规模训练数据及历史模型权重不随仓库提供；重构后未重新执行完整大规模训练。
- GitHub Actions 已配置，本地独立 CPU 环境已验证，云端运行尚待验证。

## 十四、参考文献

- Attention Is All You Need.
- Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity.
- Mixtral of Experts.
- GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints.
- RoFormer: Enhanced Transformer with Rotary Position Embedding.
- LoRA: Low-Rank Adaptation of Large Language Models.
- Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations.

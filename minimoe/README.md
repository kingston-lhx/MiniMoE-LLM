# MiniMoE-LLM
教学/研究原型。Python 3.10+，PyTorch 2.5+。Linux CUDA 推荐 BF16；Windows 可使用单卡 PyTorch，DeepSpeed/Triton 推荐 Linux/WSL2。

## 安装与测试
```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
# GPU 可选依赖，按 CUDA/PyTorch 版本安装
pip install deepspeed triton
# 随机 token 冒烟测试（不代表模型质量）
python train.py --config configs/tiny.json --data demo --out runs/smoke --steps 2 --batch 2 --accum 2 --precision fp32
```
## 数据
准备 UTF-8 JSONL，每行 `{"text":"正文"}`；SFT 每行 `{"instruction":"问题","output":"回答"}`。使用有许可的语料，预训练与评测语料应隔离。
```bash
python prepare.py --input corpus.jsonl --out data/pretrain --context 1024
python prepare.py --input instructions.jsonl --out data/sft --context 1024 --sft --tokenizer data/pretrain/tokenizer.json
```
NFKC 清洗、精确哈希去重、文档级确定性划分、仅训练集训练 byte-level BPE、预训练连续 packing。SFT 仅回答及 EOS 参与 loss，超长样本丢弃。预训练允许跨文档注意力（EOS 分隔），不是隔离 attention packing。数据处理为内存原型，不适合 TB 级语料；无近重复/污染检测。
## 训练
```bash
python train.py --config configs/dense.json --data data/pretrain --out runs/dense --steps 1000 --batch 2 --accum 8 --precision bf16
python train.py --config configs/moe.json --data data/pretrain --out runs/moe --steps 1000 --batch 2 --accum 8 --precision bf16
python train.py --config configs/dense_active.json --data data/pretrain --out runs/dense_active --steps 1000 --batch 2 --accum 8 --precision bf16
python train.py --config configs/moe.json --data data/sft --init runs/moe/model.pt --out runs/sft --steps 300 --lr 2e-5 --precision bf16
# 多卡：相同全局 token batch 时调整 accum；ZeRO 0/1/2 通过 --zero 选择
 deepspeed --num_gpus 2 train.py --deepspeed --zero 2 --config configs/moe.json --data data/pretrain --out runs/zero2 --steps 1000 --batch 2 --accum 4 --precision bf16
```
MoE 使用本地专家而非专家并行；未实现 grouped GEMM。ZeRO 3/FSDP 未实现。train.jsonl 记录 CE、专家占比、吞吐、累计峰值显存；SFT 吞吐包含 padding。每次运行使用新目录。单卡保存最终模型，DeepSpeed 另存引擎 checkpoint；未实现恢复训练 CLI。
## 评测、生成、服务
```bash
python evaluate.py --model runs/moe/model.pt --data data/pretrain
python evaluate.py --model runs/moe/model.pt --data data/pretrain --choices choices.jsonl
python inference.py --model runs/sft/model.pt --tokenizer data/pretrain/tokenizer.json --prompt '解释MoE' --chat
python benchmark.py --model runs/moe/model.pt --prompt 128 --tokens 32 --precision bf16
python benchmark.py --model runs/moe/model.pt --prompt 128 --tokens 32 --precision bf16 --triton
MODEL=runs/sft/model.pt TOKENIZER=data/pretrain/tokenizer.json PRECISION=bf16 uvicorn server:app --host 127.0.0.1 --port 8000
curl -X POST http://127.0.0.1:8000/generate -H 'Content-Type: application/json' -d '{"prompt":"Explain MoE","max_tokens":32}'
```
choices.jsonl 每行 `{"prompt":"Question: ... Answer:","choices":[" A"," B"],"answer":0}`，用平均 token log likelihood 打分。不是官方基准复现。PPL 为有效 token 加权交叉熵指数，不含辅助损失。
推理基准报告 TTFT、TPOT、输出 token/s、峰值 allocated 显存，包含同步开销，不包含网络/分词。Flash 后端强制选择，失败会报告。Triton 仅实现 inference RMSNorm，未实现反向。KV cache 使用 concat，未实现静态分页 cache。服务是串行基础 HTTP 服务，不支持 continuous batching。
## 公平对照
固定 tokenizer、数据顺序、全局 batch、训练 token 数、seed、精度、设备；至少 3 个 seed。dense_active 令 Dense FFN 宽度等于 Top-2 专家宽度和，近似匹配激活 FFN 计算量，不严格匹配 FLOPs；另外比较同 token 预算和同 GPU 小时预算。GQA 与 MHA 需要分别训练 kv_heads=2/8 的模型，不直接替换 checkpoint 权重。比较 PPL、准确率、专家分布、吞吐、峰值显存；多种 prompt/batch 下比较 cache 和 attention 后端。实际指标未测得，不得虚构。
## 验证状态
CPU 单元测试覆盖 Dense/MoE 前反向、因果遮罩、分块 cache 一致性、手写 attention 与 SDPA 一致性。smoke_log.jsonl 来自随机 token 的两步 CPU 训练，不代表模型质量。当前环境无 GPU 且无 tokenizers，真实语料、SFT、GPU/DeepSpeed/Triton/API 尚未端到端验证。

## V2 MoE 更新
新增 Router Z-Loss（默认权重 0.001），逐步记录 aux 和 z_loss。Top-1 保留原始 softmax 门控概率以保留主任务对路由器的梯度；Top-K (K>1) 重新归一化。逐专家计算包括空批次，保留分布式梯度路径。配置新增 moe_top1、moe_top4、moe_noaux、moe_noz；用相同训练命令替换配置及输出目录即可。Top-K 改变激活计算预算，不能视为严格等 FLOPs 对照。
新增稀疏输出与全专家加权参考实现的数值对照测试，覆盖 Top-1/2/4、路由梯度和负载统计。V2 CPU 测试通过，随机 token 两步训练通过；GPU 与真实语料仍待验证。

# 让模拟器更贴近真实：三轮改动记录

原版是 `groq-lpu-ddr7-sim_archive_v1.1.zip` 里的 `modular_multi_file_v1.2`，即首个提交。之后分三轮改动，每轮一个提交，运行结果都在 `results/`。三轮都在 RTX 5090 服务器上跑：纯 numpy，只用 CPU。

## 运行

```bash
export PYTHONPATH=src
python -m unittest discover -s tests       # 52 个测试，改动后仍全过
python -m lpu_ddr7 bench                    # 原版 11 节 benchmark
python realistic_bench.py                   # 第 1 轮：真实链路参数
python realistic_energy.py                  # 第 2 轮：有出处的能耗参数
python realsize_bench.py A 12               # 第 3 轮：单层 TP（batch 1/32/320）
python realsize_bench.py B 6                # 第 3 轮：TP=4 vs PP=4，4 层
python realsize_report.py outputs/realsize_A.jsonl outputs/realsize_B.jsonl
```

第 3 轮共 41 个配置。在 24 核的机器上并行约 25 分钟跑完，单进程峰值约 20 GB 内存。

## 第 1 轮：链路参数（Groq ISCA'22）

| 参数 | 原值 | 改为 | 依据 |
|---|---|---|---|
| 时钟 | 1 GHz | 0.9 GHz | GroqCard |
| 节点内一跳 | 8–12 拍 | 217 拍 | 论文 Table 2 |
| 跨节点一跳 | 160–180 拍 | 650 拍 | 722 ns |
| 每条链路带宽 | — | 12.2 GB/s | 4×25 Gbps |

- 规划器新增 `collective_hop_model="groq_mesh"`，按全互联拓扑计跳数：节点内 2 跳、跨节点 3 跳。
- 结果：规划器的最低 TPOT 从 1.01 ms 变成 1.11 ms，几乎不受影响，因为它受 DDR 带宽限制。
- Pareto 前沿全部收敛到 TP=8，即 TP 不跨出一个节点。

## 第 2 轮：能耗参数

出处见 `realistic_energy.py` 的 docstring。

- 每 token 能耗 +55%，每卡功耗从 60 W 升到 92 W。
- 每百万 token 成本只 +0.3%，因为 capex 占 97% 以上。
- 单项影响最大的是静态功耗（+37%）和 GDDR7 能耗（+16%）。

## 第 3 轮：真实层尺寸

### 硬件参数

- **tile_width 320**：一个 MXM 在 0.9 GHz 下是 184 TFLOPS，对应 GroqCard 的 188。
- **权重流**：每拍 640 B，即 576 GB/s。
- **DDR 刷新周期 400 → 1800 拍**：依据是 GDDR6 tREFI = 2 µs。原值下 320 行的 tile 躲不开刷新，DMA 调度会死循环。
- **链路串行化 `flit_cycles`**：单条 12.2 GB/s 链路每个向量占 48 拍，7 条并用占 7 拍。原模型每拍一个向量，在 W=320 时比真链路快 47 倍。

### 负载

规划器模型的 d_model 5120，FFN 4096 补零到 5120（TP=8 每卡正好 2 个完整 tile），BF16。

### 修复

batch > 16 时，gate/up/down 的累加寄存器区间重叠，输出出错。W=8 时 batch 最大只有 8，所以以前碰不到。

### 单层 SwiGLU 的 TP 加速比（相对单卡）

| batch | 链路 | TP=2 | TP=4 | TP=8 |
|---|---|---|---|---|
| 1 | 原模拟器链路 | 2.00× | 3.98× | 7.93× |
| 1 | 真实，1 条链路 | 1.99× | 3.95× | **7.61×** |
| 1 | 真实，7 条链路并用 | 1.99× | 3.96× | 7.67× |
| 32 | 真实，1 条链路 | 1.98× | 2.99× | 4.09× |
| 32 | 真实，7 条链路并用 | 1.99× | 3.93× | 6.91× |
| 320 | 真实，1 条链路 | 1.05× | 0.96× | **0.93×** |
| 320 | 真实，7 条链路并用 | 1.95× | 2.85× | 3.86× |

玩具尺寸（W=8）下 TP=8 的加速是 4.92×（hop 12）和 1.02×（hop 217）。

### TP=4 vs PP=4（4 层，batch 1）

| 链路 | 单请求延迟 TP / PP | 8 请求吞吐 TP / PP |
|---|---|---|
| hop 12（原值） | 388 / 1546 µs | 2.58 / 1.88 ktok/s |
| hop 217（节点内） | 389 / 1547 µs | 2.58 / 1.88 ktok/s |
| hop 650（跨节点） | 394 / 1548 µs | 2.55 / 1.88 ktok/s |

所有链路配置下都是 TP 赢，玩具尺寸下 hop 217 时则是 PP 赢。

### 局限

- **all-reduce 用的是环**，没有利用节点内全互联做 2 跳归约；「7 条链路并用」只是带宽上界。
- **权重流效率只有 70%**：W_down 的转置只靠一个 SXM 来做，每个 tile 要 2W 拍。
- **只放大了 FFN**：MLA、MoE、CP 的编译器要求每个维度都是 W 的整数倍，而真实 MLA 的头维 64/128/512 都不是 320 的倍数。
- **t_refpb 没有出处**：沿用原占空比 4.5%。

## 来源

- Groq ISCA'22：*A Software-defined Tensor Streaming Multiprocessor for Large-scale Machine Learning*
- Groq ISCA'20：*Think Fast: A Tensor Streaming Processor (TSP) for Accelerating Deep Learning Workloads*
- TPUv4i ISCA'21 Table 2：https://gwern.net/doc/ai/scaling/hardware/2021-jouppi.pdf
- GroqCard 数据表：https://www.mouser.com/catalog/specsheets/Molex_GroqCard_datasheet.pdf
- Micron TN-ED-03（GDDR6 tREFI）：https://www.mouser.com/pdfDocs/tned03_gddr6-4.pdf
- Micron GDDR7 通稿：https://finance.yahoo.com/news/micron-samples-next-gen-graphics-220200653.html
- FS 100G QSFP28 AOC 数据表：https://resource.fs.com/mall/resource/qsfp-100g-aoxxx-datasheet.pdf

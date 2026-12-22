# DeepSeek-V4-Pro 推理算子全景底稿

> 口径：以技术报告 v1（arXiv:2606.19348，2026-04-26）为主，用官方 `config.json`、`inference/model.py`、`inference/kernel.py` 把公式落到算子名、shape 和融合边界。论文没有逐算子给出生产推理图，因此“单/复”和通信列是“论文公式 + 官方参考实现”的工程映射；生产内核是否采用同一融合方式，以及具体并行拓扑，需查证。

## 0. 架构和精度校对（可视化增强版）

> **口径**：原有文字结论全部保留；新增图 1、图 2、视觉图例、节点映射表、读图路径和需查证清单。图内 `Vxx` 指向本章末尾的需查证项；P、D 编号分别对应后文 Prefill、Decode 两张表；“边界 1–5”对应后文《适配时最该先确认的边界》的编号。

### 0.1 原有文字结论（保留）

- **61 个主干 Transformer 层**：L0–L1 为 HCA；L2–L60 交错，偶数层 L2、4、…、60 为 CSA（30 层），奇数层 L3、5、…、59 为 HCA（29 层），合计 HCA 31 层、CSA 30 层。每个主干注意力层都另带 **128-token 滑动窗口（SWA）分支**。
- **所有主干层都是 MoE**：384 个 routed experts，每 token 激活 6 个，另有 1 个常开 shared expert，expert 中间维 3072。前 3 层（L0–L2）为 hash_moe，L3–L60 为学习路由。
- **mHC**：残差流不是一条 `d=7168` 向量，而是 `hc_mult=4` 条并行流 `[B,S,4,7168]`；每个子层（Attention、MoE 各一次）都有动态生成的 `pre/post/comb`，其中 `comb` 经约 20 轮 Sinkhorn 归一化。最后还需一次 `HC Head` 把 4 条流折叠回 1 条。
- **主要尺寸**：`d_model=7168`，Q LoRA rank 1536，128 个 query heads，`head_dim=512`，单个共享 KV head（MQA，且 K=V）；RoPE 只作用于末 64 维。输出投影分 16 组，每组 1024 维中间量，再拼成 16384 维。CSA 的 Lightning Indexer 有 64 heads、head_dim 128、Top-k 1024，压缩率 `m=4`；HCA 压缩率 `m′=128`。
- **精度不要混写**：原生 **MXFP4（E2M1）** 主要给 **routed expert 权重**（每 32 元素一个 E8M0 scale），以及 CSA Indexer 的 QK 激活/缓存路径。shared expert、绝大多数注意力和 dense 权重按 FP4+FP8 Mixed 的官方描述走 FP8；官方参考实现还有显式例外：`wo_a` 用 BF16，Compressor 的 `wkv/wgate`、router、LM Head 等用 FP32 计算/存储。KV Cache 不是全 FP8：RoPE 的 64 维保持 BF16，其余维 FP8，且压缩/窗口/尾状态是不同布局。
- **FP4 权重不等于纯 FP4 GEMM**：官方参考 `fp4_gemm` 接收 FP8 激活与 packed FP4 权重，kernel 内先做 FP4→FP8，再做 FP8×FP8 乘并按块缩放累加。论文也说明当前硬件上 FP4×FP8 的峰值算力与 FP8×FP8 相同，理论收益要等未来硬件。

### 0.2 制图口径的两处顺序校对（以原报告与官方代码为准）

- **输出投影归属**：分组段是 `o_a`（BF16）：每组 `8×512=4096→1024`，16 组并排后拼成 16384 维；随后由 `o_b` 的 GEMM 把 16384 维降回 7168 维。图 2 按 P16、P17 这样绘制，未把 `16384→7168` 标成 `wo_a`。
- **末端归一化顺序**：官方 `ParallelHead.forward` 是 `hc_head`（4 路流折叠成 1 路）→ `RMSNorm` → `LM Head`。图 1 按 `HC Head → Final RMSNorm → LM Head` 绘制，这也与 P28→P29→P30 一致。

### 0.3 图 1：全局宏观架构（Mermaid `flowchart TB`）

**图 1　主干 61 层的区间折叠、4 路残差流主线、精度/通信注记区与独立 MTP 虚线附录区。**

```mermaid
flowchart TB
  IN["input_ids<br/>[B,S]"] --> EMB["Embedding / 查表<br/>+ mHC 展开为 4 路"]
  EMB --> RES["4 路残差流<br/>[B,S,4,7168]"]

  subgraph TRUNK["主干｜61 层（HCA 31 + CSA 30）｜L0–L60｜每层含 mHC + SWA 128-token"]
    direction TB
    L01["L0–L1（2 层）<br/>mHC + HCA + SWA<br/>+ hash_moe"]
    L2["L2（1 层）<br/>mHC + CSA + SWA<br/>+ hash_moe"]
    L359["L3–L59（57 层）<br/>mHC + 偶 CSA / 奇 HCA<br/>+ SWA + 学习路由 MoE"]
    L60["L60（1 层）<br/>mHC + CSA + SWA<br/>+ 学习路由 MoE"]
    L01 --> L2 --> L359 --> L60
  end

  RES --> L01
  L60 --> HCH["HC Head<br/>4 路折叠回 1 条"]
  HCH --> FN["Final RMSNorm"]
  FN --> LM["LM Head · FP32<br/>[B,S,129280]"]
  LM --> LOG["logits<br/>参考：仅末位用于采样"]
  LOG --> SMP["采样 → 下一 token"]

  subgraph BDRY["精度 / 布局 / 通信边界（注记区，不是额外数据流）"]
    direction TB
    PREC_EXP["原生 MXFP4（E2M1）<br/>routed experts + Indexer QK<br/>权重每 32 元素一个 E8M0 scale"]
    PREC_DENSE["shared / 多数 attn+dense：FP8<br/>例外：wo_a=BF16<br/>wkv/wgate、router、LM Head=FP32"]
    PREC_KV["KV Cache 非全 FP8<br/>RoPE64=BF16，其余=FP8<br/>窗口 / 压缩 / 尾状态：异布局"]
    PREC_GEMM["fp4_gemm：FP8 激活 × FP4 权重<br/>kernel 内 FP4→FP8，再 FP8×FP8<br/>非纯 FP4 GEMM<br/>当前峰值 = FP8×FP8"]
    COMM_TP["跨设备通信｜TP 时<br/>AllReduce：o_b / Indexer 分数<br/>词表并行：Embedding AR / Logits AG"]
    COMM_EP["跨设备通信｜EP 时<br/>Dispatch：激活 FP8 发往专家<br/>Combine：BF16 回传并求和"]
  end

  subgraph MTP["MTP 独立附录区｜depth=1｜不得混入主循环"]
    direction TB
    M_WARN["独立立项；官方 generate.py 主循环未调用<br/>D32–D35 为工程推断，部分需查证"]
    M_IN["D32 输入<br/>目标塔 HC Head 前隐状态 x<br/>+ 草稿 token embedding e（共享主 Embedding）"]
    M_FUSE["D32 hnorm(x) / enorm(e)<br/>e_proj(e) + h_proj(x)<br/>输出仍为 4 路流"]
    M_BLOCK["D33 MTPBlock · layer_id=61<br/>mHC + 纯 SWA + 非 hash MoE<br/>compress_ratios[61]=0<br/>无 CSA / HCA / compressor / indexer"]
    M_HEAD["D34 hc_head + RMSNorm + 共享 LM Head<br/>logits → 草稿采样"]
    M_VERIFY["D35 目标模型多 token 验证<br/>接受 / 拒绝；尾状态回滚需查证"]
    M_WARN -.- M_IN
    M_IN --> M_FUSE --> M_BLOCK --> M_HEAD --> M_VERIFY
  end

  SMP ~~~ PREC_EXP
  SMP ~~~ M_WARN

  classDef data fill:#eef4ff,stroke:#4263eb,color:#102a43,stroke-width:1.5px
  classDef layer fill:#e7f5ff,stroke:#1971c2,color:#0b2545,stroke-width:1.6px
  classDef hc fill:#fff4e6,stroke:#f08c00,color:#663c00,stroke-width:1.8px
  classDef out fill:#f1f3f5,stroke:#495057,color:#212529,stroke-width:1.5px
  classDef prec fill:#fff9db,stroke:#e67700,color:#5c3d00,stroke-width:1.3px
  classDef comm fill:#fff0f6,stroke:#d6336c,color:#a61e4d,stroke-width:1.6px,stroke-dasharray:5 3
  classDef mtp fill:#f8f9fa,stroke:#495057,color:#212529,stroke-width:1.4px,stroke-dasharray:6 4
  classDef note fill:#ffffff,stroke:#adb5bd,color:#495057,stroke-dasharray:2 3

  class IN,EMB,RES data
  class L01,L2,L359,L60 layer
  class HCH hc
  class FN,LM,LOG,SMP out
  class PREC_EXP,PREC_DENSE,PREC_KV,PREC_GEMM prec
  class COMM_TP,COMM_EP comm
  class M_WARN,M_IN,M_FUSE,M_BLOCK,M_HEAD,M_VERIFY mtp
  style TRUNK fill:#f8fbff,stroke:#4263eb,stroke-width:1.6px
  style BDRY fill:#fffdf0,stroke:#e67700,stroke-width:1.3px,stroke-dasharray:4 3
  style MTP fill:#f8f9fa,stroke:#495057,stroke-width:2px,stroke-dasharray:7 5
```

> 静态渲染备份：[图 1 SVG](diagrams/fig1-global.svg)。如果阅读器未启用 Mermaid，可直接打开该 SVG；上面的代码块仍是可编辑源。

**读图提示**：沿着 `IN → EMB → RES → L0–L1 → L2 → L3–L59 → L60 → HC Head → Final RMSNorm → LM Head → logits` 看主干；四个区间节点合计 61 层（HCA 31、CSA 30），每层均有 SWA 128-token。下方浅黄框只是精度、布局与通信的注记，不是新增数据流；右下灰色虚线框是 MTP 附录区，与主干没有调用箭头。

### 0.4 图 2：单个主干层放大图（Mermaid `flowchart TB`）

**图 2　适用于所有主干层 L0–L60：Attention 与 MoE 两个子层各自做一次独立 mHC；按 `A_TYPE` 进入 CSA 或 HCA 分支。**

```mermaid
flowchart TB
  R_IN["输入 4 路残差流<br/>[B,S,4,7168]"]
  R_MID["Attention 后的 4 路流<br/>[B,S,4,7168]"]
  R_OUT["本层输出 4 路流<br/>[B,S,4,7168]"]

  subgraph ATTN["Attention 子层｜每个主干层 1 次｜mHC-A"]
    direction TB
    A_PRE["mHC-A 前置门控 · FP32<br/>4 路 flatten → 28672<br/>未加权 RMSNorm<br/>小 GEMM 28672→24<br/>pre4 / post4 / comb4×4"]
    A_SINK["hc_split_sinkhorn<br/>sigmoid / 2×sigmoid / softmax<br/>+ 约 20 轮行列归一化<br/>TileLang 融合 kernel"]
    A_FOLD["mHC 折叠 + Attention RMSNorm<br/>pre 加权 4 流 → [B,S,7168]"]
    A_TYPE{"层类型？"}
    A_Q["Q 通路 · P05<br/>wq_a 7168→1536 → Norm<br/>wq_b 1536→128×512<br/>逐 head Norm + RoPE64"]
    A_KWIN["SWA KV · P06<br/>wkv 7168→512 · FP32<br/>Norm + RoPE64 + 量化<br/>RoPE64=BF16 / 其余FP8<br/>写 128-token 窗口缓存"]
    A_CORE["Core Attention<br/>1 个共享 KV head · MQA · K=V · 512 维<br/>SWA 128 + 压缩项<br/>CSA ≤1024 / HCA 全部可见<br/>attention sink + online Softmax + PV"]
    A_IROPE["输出逆 RoPE64（-i）"]
    A_OA["o_a 分组投影 · BF16<br/>16 组 × 1024；4096→1024"]
    A_CAT["拼成 16384 维"]
    A_OB["o_b GEMM 16384→7168"]
    A_COMM_OB["条件通信｜TP 时<br/>AllReduce o_b 部分和"]
    A_POST["mHC-A 回写<br/>post×输出 + comb×旧4流"]

    subgraph CSA["CSA 分支｜仅 CSA 层：L2、4、…、60"]
      direction TB
      A_CSA_POOL["CSA 主 KV 压缩 · m=4 重叠窗<br/>wkv/wgate FP32 → gated pool<br/>Norm + RoPE64 → 缓存"]
      A_CSA_IK["Indexer KV · P10<br/>独立 m=4 Compressor<br/>dim128 · RoPE→Hadamard<br/>MXFP4 · 独立缓存/尾状态"]
      A_CSA_IQ["Indexer Q · P09<br/>64 heads × 128<br/>RoPE→Hadamard→MXFP4"]
      A_CSA_SCORE["Lightning Indexer · P11<br/>MXFP4 QK → ReLU<br/>×head 权重 → 求和<br/>分数→BF16"]
      A_COMM_IDX["条件通信｜TP 时<br/>AllReduce Indexer 分数"]
      A_CSA_TOP["TopK=1024 · P12<br/>因果 / 完整块 mask<br/>逐 query 压缩项索引"]
      A_CSA_IK --> A_CSA_SCORE
      A_CSA_IQ --> A_CSA_SCORE
      A_CSA_SCORE -.->|"TP 切 heads"| A_COMM_IDX
      A_COMM_IDX -.-> A_CSA_TOP
    end

    subgraph HCA["HCA 分支｜仅 HCA 层：L0–1、3、…、59"]
      direction TB
      A_HCA_POOL["HCA 主 KV 压缩 · m′=128<br/>非重叠 · wkv/wgate FP32<br/>gated pool → Norm → 缓存"]
      A_HCA_DENSE["无 Indexer / 无 TopK<br/>全部可见压缩块"]
      A_HCA_POOL --> A_HCA_DENSE
    end

    A_PRE ==> A_SINK ==> A_FOLD
    A_FOLD --> A_Q
    A_FOLD --> A_KWIN
    A_FOLD --> A_TYPE
    A_TYPE -->|"CSA 层"| A_CSA_POOL
    A_TYPE -->|"HCA 层"| A_HCA_POOL
    A_Q -.->|"共享低秩 q_residual"| A_CSA_IQ
    A_CSA_TOP -->|"索引 ≤1024/query"| A_CORE
    A_CSA_POOL -->|"压缩 KV 条目"| A_CORE
    A_HCA_DENSE -->|"全部可见压缩项"| A_CORE
    A_Q -->|"q：128×512"| A_CORE
    A_KWIN -->|"SWA 窗口 ≤128"| A_CORE
    A_CORE --> A_IROPE --> A_OA --> A_CAT --> A_OB
    A_OB -.->|"TP 时"| A_COMM_OB
    A_COMM_OB -.-> A_POST
  end

  subgraph MOE["MoE 子层｜每个主干层 1 次｜mHC-FFN"]
    direction TB
    M_PRE["mHC-FFN（M）前置 · FP32<br/>flatten 28672 → RMSNorm<br/>小 GEMM→24：pre/post/comb"]
    M_SINK["hc_split_sinkhorn<br/>独立参数 · 约 20 轮"]
    M_FOLD["pre 折叠 + ffn_norm<br/>→[B,S,7168]"]
    M_ROUTER["Router · FP32<br/>GEMM 7168→384 + Sqrt(Softplus)<br/>L0–L2 hash_moe；L3–L60 学习 TopK-6"]
    M_SHARED["Shared Expert ×1 · FP8<br/>SwiGLU 7168→3072→7168"]
    M_DISPATCH["条件通信｜EP 时<br/>Dispatch：激活 FP8"]
    M_EXPERT["Routed Experts · 6/384<br/>hidden 3072<br/>MXFP4（E2M1）· E8M0/32<br/>FP8 激活 · fp4_gemm"]
    M_COMBINE["条件通信｜EP 时<br/>Combine：BF16 回传求和"]
    M_MERGE["routed + shared 相加"]
    M_POST["mHC-FFN 回写<br/>post×输出 + comb×旧4流"]

    M_PRE ==> M_SINK ==> M_FOLD
    M_FOLD --> M_ROUTER
    M_ROUTER -->|"1 shared · 常开"| M_SHARED
    M_ROUTER -.->|"6 routed"| M_DISPATCH
    M_DISPATCH -.-> M_EXPERT
    M_EXPERT -.-> M_COMBINE
    M_COMBINE -.-> M_MERGE
    M_SHARED --> M_MERGE
    M_MERGE ==> M_POST
  end

  R_IN ==> A_PRE
  A_POST ==> R_MID
  R_MID ==> M_PRE
  M_POST ==> R_OUT

  classDef stream fill:#eef4ff,stroke:#4263eb,color:#102a43,stroke-width:1.6px
  classDef hc fill:#fff4e6,stroke:#f08c00,color:#663c00,stroke-width:1.8px
  classDef attn fill:#e6fcf5,stroke:#0ca678,color:#064e3b,stroke-width:1.3px
  classDef attnCore fill:#d3f9d8,stroke:#087f5b,color:#064e3b,stroke-width:1.8px
  classDef moe fill:#f3e8ff,stroke:#7048e8,color:#3b1c80,stroke-width:1.3px
  classDef moeCore fill:#e5dbff,stroke:#5f3dc4,color:#2e1a66,stroke-width:1.8px
  classDef comm fill:#fff0f6,stroke:#d6336c,color:#a61e4d,stroke-width:1.6px,stroke-dasharray:5 3
  classDef decision fill:#e7f5ff,stroke:#1971c2,color:#0b2545,stroke-width:1.5px

  class R_IN,R_MID,R_OUT stream
  class A_PRE,A_SINK,A_FOLD,A_POST,M_PRE,M_SINK,M_FOLD,M_POST hc
  class A_Q,A_KWIN,A_TYPE,A_CSA_POOL,A_CSA_IK,A_CSA_IQ,A_CSA_SCORE,A_CSA_TOP,A_HCA_POOL,A_HCA_DENSE,A_IROPE,A_OA,A_CAT attn
  class A_CORE attnCore
  class M_ROUTER,M_SHARED,M_EXPERT,M_MERGE moe
  class M_DISPATCH,M_COMBINE,A_COMM_IDX,A_COMM_OB comm
  style ATTN fill:#f3fff9,stroke:#0ca678,stroke-width:1.8px
  style CSA fill:#e6fcf5,stroke:#0ca678,stroke-width:1.3px
  style HCA fill:#e6fcf5,stroke:#0ca678,stroke-width:1.3px
  style MOE fill:#fbf5ff,stroke:#7048e8,stroke-width:1.8px
```

> 静态渲染备份：[图 2 SVG](diagrams/fig2-layer.svg)。这张图较长，建议放大或在新窗口打开后端详；上方的代码块仍是可编辑源。

**读图提示**：从 `R_IN` 的 `[B,S,4,7168]` 进入，先看橙色 `A_PRE ==> A_SINK ==> A_FOLD`，再沿绿色三分支 `A_Q`、`A_KWIN`、`A_TYPE→CSA/HCA` 汇入 `A_CORE`；经 `A_IROPE → A_OA → A_CAT → A_OB → A_POST` 回到 4 路流 `R_MID`。随后对 MoE 重走一次橙色 mHC-FFN 链，接紫色 `M_ROUTER` 的 shared / routed 两条分支，最后由 `M_POST` 输出 `R_OUT`。粉色虚线节点只在对应并行模式下出现，单卡路径可跳过。

### 0.5 视觉图例与原有定义

#### 0.5.1 新增视觉编码

| 类别 | 视觉编码 | 含义 | 图中例子 |
|---|---|---|---|
| 普通数据流 / 残差 | 蓝色节点、实线箭头 `-->` | 张量、权重和激活的普通传递；`==>` 为粗线，单独表示 mHC 主链 | `R_IN → A_PRE`；`R_MID → M_PRE` |
| mHC / 复合算子 | 橙色填充、粗箭头 `==>` | 动态门控、Sinkhorn、折叠、回写；属于“复”，部分已由 `hc_split_sinkhorn` 等融合 | `A_PRE ==> A_SINK ==> A_FOLD`；`M_POST ==> R_OUT` |
| 混合注意力 | 绿色节点、青绿子图边框；深绿为 Core Attention | 一条主压缩分支加一条始终存在的 SWA-128 分支；CSA 另有 TopK 检索 | `A_Q`、`A_KWIN`、`A_CSA_*`、`A_HCA_*`、`A_CORE` |
| MoE | 紫色节点、紫色子图边框 | Router、shared/routed experts、合并与回写 | `M_ROUTER`、`M_SHARED`、`M_EXPERT`、`M_MERGE` |
| 跨设备通信 | 粉色虚线边框节点、虚线箭头 | 条件通信；看箭头文字是 `TP 时`、`EP 时` 还是“共享 q_residual” | `A_COMM_IDX`、`A_COMM_OB`、`M_DISPATCH`、`M_COMBINE`、`COMM_TP`、`COMM_EP` |
| 精度与布局 | 节点内 `MXFP4`、`FP8`、`BF16`、`FP32` 标签；图 1 浅黄为边界注记框 | 精度随算子而异，不能把全图归成一种 dtype；KV 是混合布局 | `M_EXPERT`、`PREC_*`、`PREC_KV` |
| “单” / “复” | 普通节点内的 GEMM/Norm/TopK/RoPE 属“单”；橙色链和名为 Compressor、Indexer、`hc_split_sinkhorn`、`Core Attention`、Router 的节点属“复” | Grouped GEMM、FP4 GEMM 仍是“单”的算子边界，但需要专用 kernel 支持；混合链不能当作单个原生算子 | `A_OA`、`A_CSA_TOP` 为单；`A_PRE`、`A_CSA_SCORE`、`A_CORE`、`M_ROUTER` 为复 |
| 条件判断 | 菱形 `◇` | `A_TYPE` 仅表示按层号选择 CSA 或 HCA，不是实际运行时算子 | `A_TYPE`：CSA 为 L2、4、…、60；HCA 为 L0–1、3、…、59 |
| MTP | 灰色虚线边框与节点 | 独立附录区、不得混入主循环；官方 `generate.py` 主循环未调用 | `M_WARN`、`M_IN`、`M_FUSE`、`M_BLOCK`、`M_HEAD`、`M_VERIFY` |
| 虚线箭头 | 带文字的虚线箭头 | 通向粉色通信节点的虚线为条件通信（条件见节点内“TP 时 / EP 时”，CSA 分数边标“TP 切 heads”）；`共享低秩 q_residual` 是跨分支共享，不是通信；普通计算数据用实线 | `A_CSA_SCORE -.-> A_COMM_IDX`；`A_Q -.-> A_CSA_IQ` |

#### 0.5.2 原有“单/复/通信”定义（保留）

- **单**：边界清楚的单个算子，可下沉成单个常规或专用 kernel（GEMM/GEMV、Grouped GEMM、RMSNorm、Softmax、TopK、RoPE、采样等）。“单”不等于开箱即用，FP4、块缩放、分组布局仍可能需要专用 kernel 或 epilogue。
- **复**：复合算子组，逻辑上要拆成多个算子，或者已经由自定义融合/mega-kernel 替换；括注“已融合”只表示官方代码有融合实现，不表示它是单个框架原生算子。
- **通信列**：“否”指单卡下该算子自身不需要跨设备通信；“TP-AR”为官方参考实现里张量并行后的 AllReduce；“EP Dispatch/Combine”为报告 §3.1 专家并行路径。若生产使用 PP、CP 或不同 TP/EP 组合，层边界和注意力的额外通信不在本列展开，需查证。

### 0.6 图中节点 ↔ 算子表 ↔ 边界映射

> “精度/通信”列中，`复`、`单`沿用 0.5 的定义；跨设备通信均为条件式，前提见图内 `TP 时`、`EP 时`。`Vxx` 对应 0.9 的需查证清单。

| 图中节点 | 所属层/子层 | 对应 P01–P06 或 D32–D35 | 精度/通信 | 需查证项 |
|---|---|---|---|---|
| `IN`、`EMB`、`RES` | 全局入口与 mHC 展开 | P01 | 单（Lookup + 广播）｜`[B,S,4,7168]`；TP 词表并行时 Embedding AllReduce | V02 |
| `L01`、`L2`、`L359`、`L60` | 主干 L0–L60 区间；每层含 mHC、Attention、MoE | P01–P27 的层内循环；边界 1–4 | 61 层；HCA 31、CSA 30；L0–L2 hash_moe，L3–L60 学习路由；每层 SWA 128-token | — |
| `HCH`、`FN`、`LM`、`LOG`、`SMP` | 主干后的 HC Head、Final RMSNorm、LM Head、logits、采样 | P28、P29、P30、P31；边界 3 | HC Head 为复；Final Norm/采样为单；LM Head 为单 GEMM，参考 FP32；词表并行时 AllGather | V02 |
| `A_PRE`、`A_SINK`、`A_FOLD` | Attention 子层的 mHC-A 前置、Sinkhorn、折叠与 Attention RMSNorm | P02、P03、P04；边界 3 | 复｜参考 FP32；`hc_split_sinkhorn` 已融合；无跨设备通信 | V01 |
| `A_Q` | Attention Q 通路 | P05 | 复（GEMM + Norm + 逐 head Norm + RoPE64）｜多数注意力权重 FP8；RoPE64 为 BF16；无 intrinsic 通信 | — |
| `A_KWIN` | SWA KV 分支，最近 128-token 窗口 | P06；边界 2 | 复（GEMV + Norm + RoPE + 量化写缓存）｜`wkv` 参考 FP32；RoPE64=BF16，其余=FP8；环形 128 槽 | V03、V04 |
| `A_TYPE` | 主干层类型选择 | 决定读取 P07–P13 的 CSA 或 HCA 行；边界 1、2 | 条件判断，不是可执行算子；CSA：L2、4、…、60；HCA：L0–1、3、…、59 | — |
| `A_CSA_POOL` | CSA 主 KV 压缩分支 | P07、P08；边界 2 | 复（`wkv/wgate` 投影 + gated pool + Norm + RoPE + 写缓存）｜参考 FP32；`m=4` 重叠窗 | V01、V03、V04 |
| `A_HCA_POOL`、`A_HCA_DENSE` | HCA 主 KV 压缩与稠密压缩覆盖 | P07、P08、P13；边界 2 | 复（gated pool）｜`wkv/wgate` 参考 FP32；`m′=128` 非重叠；只对压缩前缀稠密，不是对原始 token 稠密 | V01、V03、V04 |
| `A_CSA_IQ`、`A_CSA_IK` | CSA Lightning Indexer 的 Q 与独立 KV 压缩器 | P09、P10；边界 1、2 | 复｜64 heads × dim128；QK 激活/缓存走 MXFP4；参考实现含 Hadamard 旋转；独立 KV 缓存与尾状态 | V03、V04 |
| `A_CSA_SCORE`、`A_COMM_IDX` | Indexer 打分与 TP 分数归并 | P11；边界 1 | 复（MXFP4 QK → ReLU → head 加权求和）｜分数转 BF16；TP 切 Indexer heads 时条件 AllReduce | V01、V02、V04 |
| `A_CSA_TOP` | CSA 逐 query 的压缩条目选择 | P12；边界 1、2 | 单（TopK）＋索引重映射｜`k=1024`；因果/完整块 mask；无通信 | V01、V03 |
| `A_CORE` | CSA/HCA 共用的 Attention 核心 | P14；边界 1、2 | 复（自定义 `sparse_attn`）｜1 个共享 KV head（MQA、K=V、512 维）；SWA 128 始终拼接；CSA 加 TopK 压缩项、HCA 加全部可见压缩项；attention sink + online Softmax + PV；无 intrinsic 通信 | V01、V03、V04 |
| `A_IROPE`、`A_OA`、`A_CAT`、`A_OB`、`A_COMM_OB`、`A_POST` | 输出逆 RoPE、分组输出投影、拼接、`o_b`、残差回写 | P15、P16、P17、P18；边界 3 | `A_IROPE`、`A_OA`、`A_CAT`、`A_OB` 为单（`o_a` 是 16 组、每组 1024、BF16 的 Grouped GEMM；`o_b` 16384→7168）；`A_POST` 为复；TP 时 `o_b` 后 AllReduce | V01、V02、V04 |
| `M_PRE`、`M_SINK`、`M_FOLD` | MoE 子层独立 mHC-FFN 前置、Sinkhorn、折叠与 `ffn_norm` | 对应 P02–P04 的 FFN 版，P19；边界 3 | 复｜参考 FP32；与 Attention 侧使用不同的 `hc_*` 参数；无通信 | V01 |
| `M_ROUTER` | MoE Router | P20；边界 4 | 复（gate GEMM + Sqrt(Softplus) + bias/TopK/gather/normalize）｜参考 FP32；L0–L2 hash 查表，L3–L60 学习 TopK-6；无 intrinsic 通信 | — |
| `M_DISPATCH`、`M_COMBINE` | EP 的专家分发与合并 | P21、P25；边界 4 | 复，条件通信｜EP 时 Dispatch 发 FP8 激活、Combine 回 BF16 并求和；单卡跳过其跨设备语义 | V02 |
| `M_EXPERT` | 6/384 routed experts 的专家计算 | P22、P23、P24；边界 4 | 复（grouped GEMM + SwiGLU + down）｜hidden 3072；MXFP4（E2M1）权重、每 32 元素 E8M0；FP8 激活；`fp4_gemm` 内 FP4→FP8 再 FP8×FP8，不是纯 FP4 GEMM | V01、V04 |
| `M_SHARED`、`M_MERGE` | 常开 shared expert 与 routed+shared 相加 | P26；边界 4 | `M_SHARED` 为复（SwiGLU MLP）｜1 个、FP8 权重、非 routed；`M_MERGE` 为单（add）；通常无 EP 通信 | V01、V02 |
| `M_POST` | MoE 的 mHC-FFN 回写 | P27；边界 3 | 复｜`post` 扩张 + `comb` 混合 4 路旧流；无通信 | V01 |
| `PREC_EXP`、`PREC_DENSE`、`PREC_KV`、`PREC_GEMM` | 图 1 的精度、布局边界注记区 | 概括 P14、P22–P25、P30 等；边界 2、4 | 注记，非数据流：MXFP4 归 routed experts 权重与 Indexer QK；FP8 归 shared 与多数 attn/dense；显式 BF16/FP32 例外；KV 是 RoPE64 BF16＋其余 FP8 的异布局 | V03、V04 |
| `COMM_TP`、`COMM_EP` | 图 1 的跨设备通信边界注记 | 对应 P11、P17、P21、P25、P30；边界 1、2、4 | 条件通信：TP 时 AllReduce（`o_b` 输出、Indexer 部分分数等）；词表并行 AllReduce/AllGather；EP 时 Dispatch/Combine | V02 |
| `M_IN`、`M_FUSE` | MTP 输入融合（独立附录区） | D32 | 复（2×RMSNorm + 2×线性 + add）｜取目标塔 HC Head 前多流隐状态 x、草稿 token embedding e（共享主 Embedding）；输出仍 4 路流；不在主循环 | V05、V06 |
| `M_BLOCK` | 单层 MTP draft block | D33 | 复（mHC + attention + MoE）｜`layer_id=61`、`compress_ratios[61]=0`：纯 SWA（无 CSA/HCA/Compressor/Indexer）＋非 hash MoE；共享主 Embedding/LM Head | V05、V06 |
| `M_HEAD`、`M_VERIFY`、`M_WARN` | MTP 输出采样与目标验证、附录区警示 | D34、D35 | 复｜D34：hc_head + RMSNorm + 共享 LM Head；D35：目标塔多 token 验证/接受/拒绝，回滚属通用工程推断；灰色虚线区独立立项，`generate.py` 未调用 | V05、V06 |

### 0.7 边界到节点：先看什么

| 边界 | 关键节点 | 一眼看懂的重点 |
|---|---|---|
| 边界 1：CSA 检索链是复合瓶颈 | `A_Q`、`A_CSA_IQ`、`A_CSA_IK`、`A_CSA_SCORE`、`A_COMM_IDX`、`A_CSA_TOP`、`A_CORE` | 每个 query 先做 MXFP4 Indexer QK、ReLU/head 加权，再由 BF16 TopK-1024 选压缩条目，最后进入变长 sparse attention；不是普通 FlashAttention，也不是普通 MoE TopK |
| 边界 2：压缩缓存不是普通 paged KV | `A_KWIN`、`A_CSA_POOL`、`A_HCA_POOL`、`A_CSA_IK`、`A_CORE`、`PREC_KV` | 同时存在 SWA-128 环形状态、CSA/HCA 未闭合尾状态、已压缩条目和独立 Indexer 缓存；RoPE64 为 BF16、其余 FP8，窗口/压缩/尾状态异布局 |
| 边界 3：mHC 不是加一条 residual | `A_PRE`、`A_SINK`、`A_FOLD`、`A_POST`、`M_PRE`、`M_SINK`、`M_FOLD`、`M_POST`、`HCH` | 每层有两次独立 mHC（Attention、MoE 各一次），每次动态生成 pre/post/comb 并做约 20 轮 Sinkhorn；末尾还需 HC Head 才能接普通 RMSNorm + LM Head |
| 边界 4：MoE / FP4 需专用专家内核 | `M_ROUTER`、`M_DISPATCH`、`M_EXPERT`、`M_COMBINE`、`M_SHARED`、`PREC_EXP`、`PREC_GEMM` | routed expert 是 MXFP4 权重 × FP8 激活的 grouped GEMM（kernel 内转成 FP8×FP8），不是纯 FP4 GEMM；shared expert 是 FP8；hash 路由只在前 3 层；EP 的 dispatch/combine 是条件通信 |
| 边界 5：MTP 的推理接入要单独立项 | `M_WARN`、`M_IN`、`M_FUSE`、`M_BLOCK`、`M_HEAD`、`M_VERIFY` | 图 1 右下灰色虚线区是唯一 MTP 入口；D32–D35 是工程推断；`generate.py` 主循环未调用；验证/拒绝后的缓存回滚和并行切分要另查 |

### 0.8 最短读图路径（8 条）

1. **先看全局计数**：`IN → EMB → RES → L01 → L2 → L359 → L60 → HCH → FN → LM → LOG`；确认是“61 层 = HCA 31 + CSA 30”，每层都有 SWA-128，而不是 61 个展开节点。
2. **再看主残差流**：`R_IN ==> A_PRE ==> A_SINK ==> A_FOLD` 把 4 路流折成一条给 Attention；`M_PRE ==> M_SINK ==> M_FOLD` 在 MoE 前独立再做一次；两个子层结尾各由 `A_POST`、`M_POST` 写回 4 路流。
3. **看三分支 KV**：`A_FOLD → A_Q / A_KWIN / A_TYPE`；`A_KWIN` 是始终存在的 SWA-128，`A_TYPE` 按层号进入 CSA 或 HCA。共享 KV 只有 1 个 head（MQA、K=V、512 维），RoPE 只转末 64 维。
4. **看 CSA 检索**：`A_Q -.- A_CSA_IQ`、`A_CSA_IK → A_CSA_SCORE → A_COMM_IDX → A_CSA_TOP → A_CORE`；注意 Indexer QK 是 MXFP4，TopK=1024，且 `A_CSA_IK` 缓存与主 KV 缓存彼此独立。
5. **看 HCA 对照**：`A_TYPE → A_HCA_POOL → A_HCA_DENSE → A_CORE`；没有 Indexer/TopK，`m′=128` 非重叠压缩，稠密只发生在压缩前缀上，SWA-128 仍照常拼接。
6. **看输出投影**：`A_CORE → A_IROPE → A_OA(BF16 分组) → A_CAT(16384) → A_OB(7168) → A_COMM_OB → A_POST`；`A_COMM_OB` 只是 TP 时的条件 AllReduce，单卡不出现。
7. **看 MoE 的精度与通信**：`R_MID ==> M_PRE → M_ROUTER → M_SHARED / M_DISPATCH → M_EXPERT → M_COMBINE → M_MERGE → M_POST`；`M_EXPERT` 是 6/384、hidden 3072、MXFP4 权重×FP8 激活，shared 是 FP8；EP 的粉色虚线只是条件路径。
8. **最后看独立 MTP**：图 1 右下灰色虚线区 `M_WARN → M_IN → M_FUSE → M_BLOCK → M_HEAD → M_VERIFY`；它共享 Embedding/LM Head、`layer_id=61` 且权重压缩率为 0（纯 SWA＋非 hash MoE），但**不在主循环里**，D32–D35 与回滚事项分别看 V05、V06。

### 0.9 需查证清单（本章不确定项集中列）

- **V01｜生产融合边界与内核选型**：报告只说用一组 TileLang 融合 kernel 替换大量细粒度 ATen 算子、MoE 用 MegaMoE；官方开源 `model.py/kernel.py` 是参考实现。生产 prefill/decode 中 mHC、Compressor、Indexer、`sparse_attn`、`fp4_gemm`、MegaMoE 各自实际覆盖哪些操作的边界，以及是否存在更细的联合融合，需查证。
- **V02｜生产并行拓扑与集合通信**：报告明确 EP 的 Dispatch/Combine（Dispatch FP8、Combine BF16）与 wave 重叠；官方参考实现里又能看到 TP AllReduce、词表并行 AllReduce/AllGather。生产部署到底采用何种 TP/EP/DP/PP/CP 组合、是否改用 ReduceScatter、Indexer 分数是否仍 AllReduce、KV Cache 的 rank 所有权如何划分，需查证。
- **V03｜生产 KV Cache 布局与 kernel 协同**：论文给出了异构 KV、尾状态缓存、对齐和 batch-invariant 双 kernel 的概念；具体硬件的块对齐、窗口淘汰、压缩/未压缩条目的页布局、SWA 回放策略，以及生产 decode 是否采用该双 kernel，需查证。
- **V04｜参考实现细节与生产主注意力的实际精度**：官方参考的 Indexer Q/K 有 Hadamard 旋转及 FP4 量化-反量化模拟；参考 `sparse_attn` 以 BF16 张量承载 Q/KV 做在线注意力，而论文的 KV Cache 是 RoPE64 BF16＋其余 FP8 的混合存储。生产内核的量化落点、主注意力内积/累加 dtype、HCA 长上下文 split 方式需查证。
- **V05｜MTP 的完整投机协议**：报告只说明沿用 V3 的 MTP、深度 1，官方开源 `generate.py` 主循环未调用 MTP，只有 `MTPBlock`。单头作 EAGLE 型 draft head 时的草稿步数、链式/树形策略、验证规则、批处理方式和框架接入方式不在报告内，D32–D35 属工程推断，需查证。
- **V06｜MTP 缓存事务与并行切分**：草稿候选被拒绝后，如何回滚/截断草稿写入的 SWA KV、Compressor 未闭合尾状态及未提交压缩块；草稿侧是否预填充缓存、如何与目标塔共享 Embedding/LM Head，以及 MTPBlock 的 TP/EP 切分与 collective，均需查证。

---

## 1. Prefill：一次处理完整提示词（大 `S`，按逻辑整段 prefill）

| # | 算子/算子组 | 在 V4-Pro 中的具体形态 | 单/复 | 跨设备通信 |
|---|---|---|---|---|
| P01 | Embedding / 查表 + mHC 展开 | `input_ids→[B,S,7168]`；官方参考的词表并行嵌入在末尾 AllReduce；随后每 token 复制成 4 路残差流 `[B,S,4,7168]`。 | 单（Lookup；复制可为广播/视图） | 是（词表并行 AllReduce）；否则否 |
| P02 | mHC-A 前置门控（Attention 前） | 4 路流 flatten 到 28672 维；未加权 RMSNorm；小 GEMM `28672→24`，产生 `pre(4)`、`post(4)`、`comb(4×4)` 的 raw 混合参数；参考实现用 FP32。 | 复（归一化 + 小 GEMM） | 否 |
| P03 | `hc_split_sinkhorn` | 对 24 个 mix 参数做 sigmoid、`2×sigmoid`、softmax，再约 20 轮 Sinkhorn 行/列归一化；官方是 TileLang 融合 kernel，不是普通 Softmax。 | 复（已融合） | 否 |
| P04 | mHC 折叠 + Attention RMSNorm | `pre` 加权求和 4 路流 `→[B,S,7168]`；再过 `attn_norm` RMSNorm，得到 Q/KV 投影输入。 | 复（加权归约 + Norm，可融合） | 否 |
| P05 | Q 通路 | `wq_a` GEMM `7168→1536`；RMSNorm；`wq_b` GEMM `1536→128×512`；逐 head RMSNorm；末 64 维部分 RoPE（压缩 RoPE/YaRN 配置）。 | 复（GEMM + Norm + RoPE） | 否（TP 只切 heads 时无 collective） |
| P06 | SWA KV 分支 | `wkv` GEMM `7168→512`；RMSNorm；末 64 维 RoPE；非 RoPE 维量化为 FP8；写入最近 128 token 的环形状态缓存。61 个主干层都有。 | 复（GEMM + Norm + RoPE + 量化写缓存） | 否 |
| P07 | 压缩投影 `W^KV / W^Z` | CSA：两套 KV + 两套 gate 投影，合计各 1024 维；HCA：一套 KV + 一套 gate，各 512 维。官方参考 Compressor 用 FP32 计算。 | 单（各为 GEMM；可并成 Grouped/融合投影） | 否 |
| P08 | Gated pooling Compressor | CSA `m=4`：相邻窗口各取一路拼成 `2m=8` 项（重叠）；HCA `m′=128`：非重叠 128 项。`Z + positional bias → Softmax → 加权求和 KV → RMSNorm → 部分 RoPE → 写压缩缓存`；未满块只留尾状态。输出长度约 `n/m` 或 `n/m′`。 | 复（reshape/unfold + bias + Softmax + weighted reduce + Norm/RoPE + 缓存） | 否 |
| P09 | Indexer Q（仅 CSA） | 共享主 Q 的低秩 `q_residual`；独立的 `wq_b` 投影到 `64×128`；部分 RoPE → Hadamard 旋转 → FP4 量化（QAT 推理；参考实现为量化-反量化）；另 `weights_proj(h)→64` 个 head 权重（BF16）。 | 复 | 否 |
| P10 | Indexer KV 压缩（仅 CSA） | 独立 Compressor（`head_dim=128`，`m=4` 重叠）：`wkv/wgate` 投影 → gated pool → RMSNorm → RoPE → Hadamard → FP4；有独立 Indexer KV 缓存和尾状态。 | 复 | 否 |
| P11 | Lightning Indexer score | FP4 QK^T（64 heads × 128 维）→ ReLU → 逐 head 权重相乘 → 沿 head 求和 → 因果/完整块 mask；分数由 FP32 转 BF16 供选择。 | 复（Batched GEMM + ReLU + 加权归约） | 是（TP 切 Indexer heads 时 AllReduce 部分分数） |
| P12 | TopK 选块 | 每个 query 在可见压缩条目中取 Top-k=1024（可见条目不足则取现有数量，占位 -1）；索引加 offset 指向“窗口 KV + 压缩 KV”的合并缓存。 | 单（TopK）；索引重映射是附加操作 | 否 |
| P13 | HCA 可见性/稠密分支 | 无 Indexer、无 TopK；所有已完整压缩块都对后续 query 可见，当前未闭合块只走 SWA；对长度约 `n/128` 的压缩序列做稠密注意力。 | 复（mask/索引构造）；核心注意力见 P14 | 否 |
| P14 | Core sparse/dense-compressed attention | 官方 TileLang `sparse_attn`：按每 query 索引 gather `K=V`；128 heads 共享 1 个 512 维 KV head（MQA）；QK^T → per-head attention sink 加到 Softmax 分母 → online Softmax → PV。SWA 的 128 个窗口项始终拼接；CSA 再加 ≤1024 个压缩项，HCA 加全部可见压缩项。不显式生成 `S×N` 分数矩阵。 | 复（已融合的自定义 kernel） | 否 |
| P15 | 输出反旋转 | attention 输出末 64 维做 RoPE 逆旋转（位置 `-i` / 共轭），然后进入输出投影。 | 单（RoPE epilogue） | 否 |
| P16 | 分组输出投影 A（`o_a`） | 128 heads 按 `g=16` 组，每组 `8×512=4096→d_g=1024`；对角块 Grouped GEMM，输出拼接为 16384 维；参考实现用 BF16 算 `o_a`。 | 单（Grouped/Batched GEMM） | 否 |
| P17 | 输出投影 B（`o_b`） | `[B,S,16384]→[B,S,7168]` GEMM；官方参考为 RowParallelLinear，输出需要 AllReduce。 | 单（GEMM） | 是（TP AllReduce）；否则否 |
| P18 | mHC-A 残差回写 | attention 输出乘 `post`（4 路广播）+ `comb` 混合旧的 4 路残差流 `→[B,S,4,7168]`。 | 复（expand + stream mix） | 否 |
| P19 | mHC 前置（FFN 前）+ `ffn_norm` | 复用 P02–P04 的机制，使用 `hc_ffn` 参数；折叠后的单流再经 `ffn_norm` RMSNorm 后进 MoE。 | 复 | 否 |
| P20 | MoE Router | gate GEMM `7168→384`；`Sqrt(Softplus)`；noaux_tc bias 只影响选专家，原始分数 gather 后归一化并乘 `routed_scaling=2.5`。L0–L2 为 hash_moe：索引取 `tid2eid[token_id]` 静态查表（仍算 gate 分数来加权）；L3–L60 为学习路由 TopK，`k=6`。 | 复（GEMM + 激活 + TopK/查表 + gather/normalize） | 否（各 rank 复算 gate） |
| P21 | EP Dispatch | 按 6 个目标专家重排 token；激活以 FP8 发往专家所在 rank；报告用 pull 式远程读取和 wave 流水。官方小参考 `model.py` 按 TP 专家分片后 AllReduce，并未实现该 EP 路径。 | 复（permute/pack + 通信；可进 MegaMoE） | 是（EP Dispatch，All-to-All 类） |
| P22 | Routed Expert Linear-1 | 每 token 激活 6 个 routed expert；`w1/w3` 的 gate/up 投影 `7168→3072`（可合并成 gate_up）；Grouped GEMM。权重 MXFP4（每 32 元素 E8M0 scale），激活 FP8/128 块；`fp4_gemm` 在 kernel 内 FP4→FP8 后做 FP8×FP8。 | 单（Grouped GEMM；需专用 FP4 权重 kernel） | 否（通信在 dispatch/combine） |
| P23 | Clamped SwiGLU + 路由权重 | `gate.clamp(max=10)`，`up.clamp(-10,10)`，`SiLU(gate) × up`；再乘路由权重（参考实现先乘权重再做 down）。 | 单（逐元素，可并入 GEMM epilogue） | 否 |
| P24 | Routed Expert Linear-2 | `w2` GEMM `3072→7168`；每个 token-expert 位乘权重后 scatter-add 回 token；同样 FP8 激活 × MXFP4 权重。 | 单（Grouped GEMM）+ 复（scatter/加权和） | 否 |
| P25 | EP Combine / MegaMoE | 专家输出回传原 token 位置，BF16 combine 并加和；报告 MegaMoE 把 dispatch、gate/up、SwiGLU、down、combine 按专家 wave 重叠为一个流水 mega-kernel。具体逐算子融合边界和生产内核实现需查证。 | 复（已融合 mega-kernel） | 是（EP Combine，All-to-All 类） |
| P26 | Shared Expert + 残差相加 | 1 个常开共享 SwiGLU MLP：`7168→3072→7168`，同样 clamp；权重属于非 routed 的 dense 部分，默认 FP8 而非 FP4；结果与 routed 输出相加。 | 复（标准 SwiGLU MLP，可融合） | 否（官方参考复制）；生产是否 TP 切分需查证 |
| P27 | mHC-B 残差回写 | 同 P18：`post` 扩张 FFN 输出 + `comb` 混合 FFN 前的 4 路残差，进入下一层。 | 复 | 否 |
| P28 | 最终 HC Head | 61 层后，4 路流 flatten → RMSNorm → 小线性 → 4 个折叠权重 → sigmoid（+eps）→ 加权折叠为单流 `d=7168`；官方 `hc_head` / `ParallelHead.hc_head`。 | 复 | 否 |
| P29 | Final RMSNorm | `d=7168` 的逐 token RMSNorm；参考实现 FP32 归一化后 cast。 | 单 | 否 |
| P30 | LM Head | GEMM `7168→129280`；官方参考 prefill 只取最后位置 `x[:,-1]` 算 logits（生成第一个 token 所需）；权重参考存 FP32；词表 TP 时各 rank AllGather logits。 | 单（GEMM；单 token 时为 GEMV） | 是（词表并行 AllGather）；否则否 |
| P31 | Logits 后处理 / 采样 | temperature 缩放 → FP32 Softmax；官方 `generate.py` 用 Gumbel-max（除指数噪声后 argmax）。top-p、top-k、重复惩罚是部署框架策略，报告未规定。 | 单（Softmax/argmax，可融合采样） | 否 |

---

## 2. Decode：每步一个请求新增 1 个 token（`q_len=1`；`B` 个活跃请求拼批）

| # | 算子/算子组 | 在 V4-Pro 中的具体形态 | 单/复 | 跨设备通信 |
|---|---|---|---|---|
| D01 | Embedding / 查表 + mHC 展开 | 新增 token `[B,7168]` 查表；词表并行参考实现做 AllReduce；复制 4 路流 `[B,4,7168]`。 | 单（Lookup；复制可为广播/视图） | 是（词表并行 AllReduce）；否则否 |
| D02 | mHC-A 前置门控（Attention 前） | `[B,28672]` flatten → 未加权 RMSNorm → 小 GEMM `28672→24`，生成 pre/post/comb；参考 FP32。矩阵的 `M=B` 很小，受权重读取/发射延迟支配。 | 复（归一化 + 小 GEMM） | 否 |
| D03 | `hc_split_sinkhorn` | 每 token 一组 24 个 mix 参数：sigmoid、softmax、约 20 轮 Sinkhorn 行/列归一化；融合 kernel。 | 复（已融合） | 否 |
| D04 | mHC 折叠 + Attention RMSNorm | `pre` 加权求 4 路流 → `[B,7168]`；再经 `attn_norm` RMSNorm。 | 复（归约 + Norm） | 否 |
| D05 | Q 通路 | `wq_a` GEMV/skinny GEMM `7168→1536`；RMSNorm；`wq_b` 到 `128×512`；逐 head RMSNorm；末 64 维 RoPE。`M=B`，计算受权重带宽限制。 | 复（GEMM/GEMV + Norm + RoPE） | 否 |
| D06 | SWA KV 单 token 更新 | `wkv` `7168→512` 的 GEMV；RMSNorm；末 64 维 RoPE；其余维量化为 FP8；把新 token 写入 128 槽环形窗口并覆盖最旧槽。 | 复（GEMV + Norm + RoPE + 量化写入） | 否 |
| D07 | Compressor 尾状态累积 | 每步对当前 token 做 `wkv/wgate` 投影并写入状态缓冲；CSA 每 4 token 才闭合一个压缩窗（还需保留前一组重叠），HCA 每 128 token 才闭合一组。未到边界时只更新尾状态，不生成压缩条目。 | 复（小 GEMM + 环形/尾状态更新） | 否 |
| D08 | Compressor 闭合与写缓存 | 到边界时，对缓冲的 `Z+bias→Softmax→加权求和→RMSNorm→部分 RoPE→FP8 量化`，追加 1 个压缩 KV 条目到该层缓存；CSA 同时触发独立 Indexer K 的闭合。 | 复（Softmax + weighted reduce + Norm/RoPE + 量化写缓存） | 否 |
| D09 | Indexer Q（仅 CSA） | 共享 `q_residual`，独立 `wq_b` GEMV 到 `64×128`；RoPE → Hadamard → FP4 量化；`weights_proj(h)→64` 个权重（BF16）。 | 复 | 否 |
| D10 | Indexer KV 尾状态（仅 CSA） | 独立 Compressor 每步更新 128 维 K 的尾状态；每 4 token 闭合一个条目，经 RMSNorm/RoPE/Hadamard/FP4 后追加到 Indexer 专用缓存。 | 复（尾状态更新 + 周期闭合） | 否 |
| D11 | Lightning Indexer score | 1 个 query 对缓存中所有已可见压缩 K 做 FP4 QK 乘（GEMV/小 matmul，64 heads × 128 维）→ ReLU → 乘 head 权重 → 沿 head 求和 → mask；分数转 BF16。长上下文读取的 K 条目数约 `n/4`。 | 复（GEMV + ReLU + 加权归约） | 是（TP 切 Indexer heads 时 AllReduce 部分分数） |
| D12 | TopK 选块 | 每请求在可见压缩条目中取 `min(1024, 可见数)`；1M 上下文约 25 万候选里选 1024；索引偏移为“窗口 + 压缩”合并地址，预留 -1 槽。 | 单（TopK）；索引重映射为附加操作 | 否 |
| D13 | HCA 索引/可见性 | 无 Indexer 和 TopK；为每个请求枚举所有已完整压缩条目（1M 上下文约 8192 条）再加 128 窗口；稠密覆盖压缩前缀。 | 复（mask/索引构造） | 否 |
| D14 | Core sparse/dense-compressed attention | 每请求 `q_len=1`；gather ≤128 个窗口项 + CSA ≤1024 个压缩项（合计 ≤1152），或 HCA 的全部可见压缩项（可上万）；128 heads 共享同一 KV head（K=V）；`sparse_attn` 内完成 QK、attention sink、online Softmax、PV。长上下文时以读缓存和带宽/延迟为主。 | 复（已融合的自定义 kernel） | 否 |
| D15 | 输出反旋转 | attention 输出末 64 维做位置 `-i` 的 RoPE 逆旋转。 | 单（RoPE epilogue） | 否 |
| D16 | 分组输出投影 A（`o_a`） | `B` 个 token 的 128 heads 分 16 组，每组 `4096→1024`；Grouped GEMV/skinny GEMM；参考 BF16。 | 单（Grouped/Batched GEMV/GEMM） | 否 |
| D17 | 输出投影 B（`o_b`） | `[B,16384]→[B,7168]` GEMM；参考 RowParallel，输出 AllReduce。 | 单（GEMM） | 是（TP AllReduce）；否则否 |
| D18 | mHC-A 残差回写 | `post` 扩张 + `comb` 混合 4 路残差流。 | 复 | 否 |
| D19 | mHC 前置（FFN 前）+ `ffn_norm` | 同 D02–D04 的 FFN 版本（`hc_ffn` 参数），折叠后经 `ffn_norm` RMSNorm，进 MoE。 | 复 | 否 |
| D20 | MoE Router | `M=B`：gate GEMV `7168→384`；`Sqrt(Softplus)`；bias 仅用于选择；原始分数 gather/归一化/乘 2.5。L0–L2 hash 查表，L3–L60 学习 TopK-6。 | 复（GEMV + 激活 + TopK/查表 + gather/normalize） | 否（gate 复算） |
| D21 | EP Dispatch | 每个新 token 只产生 6 个 token-expert 对；小包、延迟敏感。报告用 wave 化调度，把 dispatch 与下一批 wave 的专家计算重叠；pull 式读取激活。 | 复（permute/pack + 通信；可进 MegaMoE） | 是（EP Dispatch，All-to-All 类） |
| D22 | Routed Expert Linear-1 | 每个被命中专家只拿到少量 token：Grouped GEMV/skinny GEMM `7168→2×3072`；FP8 激活 × MXFP4 权重（kernel 内 cast 到 FP8）；受权重流式读取限制。 | 单（Grouped GEMV/GEMM；需 FP4 kernel） | 否（通信在 dispatch/combine） |
| D23 | Clamped SwiGLU + 路由权重 | `gate` 上界 10，`up` 限 `[-10,10]`，`SiLU(gate)×up`；乘路由权重（参考先乘再做 down）。 | 单（逐元素，可融合） | 否 |
| D24 | Routed Expert Linear-2 | `w2` `3072→7168` 的 Grouped GEMV/skinny GEMM；FP8×MXFP4；按 token-expert 位置加权 scatter-add。 | 单（Grouped GEMV/GEMM）+ 复（scatter/加权和） | 否 |
| D25 | EP Combine / MegaMoE | 专家输出以 BF16 回传并相加；报告 MegaMoE 把 dispatch、gate/up、SwiGLU、down、combine 做细粒度流水融合。decode 的通信占比高，尤其依赖这一重叠。 | 复（已融合 mega-kernel） | 是（EP Combine，All-to-All 类） |
| D26 | Shared Expert + 残差相加 | 常开共享 SwiGLU MLP `7168→3072→7168`，同样 clamp；默认 FP8 权重；与 routed 输出相加。 | 复（标准 SwiGLU MLP，可融合） | 否（官方参考复制）；生产是否 TP 需查证 |
| D27 | mHC-B 残差回写 | `post` 扩张 FFN 输出 + `comb` 混合 4 路旧残差；进入下一层。 | 复 | 否 |
| D28 | 最终 HC Head | 4 路流 flatten → RMSNorm → 小线性 → 4 个权重 → sigmoid(+eps) → 加权折叠为单流 `7168`。 | 复 | 否 |
| D29 | Final RMSNorm | `d=7168` RMSNorm。 | 单 | 否 |
| D30 | LM Head | `[B,7168]→[B,129280]` GEMV/GEMM；参考权重 FP32；词表并行时 AllGather 各 rank 的 vocab shard logits。 | 单（GEMV/GEMM） | 是（词表并行 AllGather）；否则否 |
| D31 | Logits 后处理 / 采样 | temperature 缩放 → FP32 Softmax → Gumbel-max 或 argmax；得到下一 token 并送入下一步 D01。 | 单（可融合采样） | 否 |
| D32 | 【可选】MTP 输入融合 | 取目标塔末层、HC Head 折叠前的多流隐状态 `x`，以及草稿输入 token 的 embedding `e`；`hnorm(x)`、`enorm(e)` 两个 RMSNorm；`e_proj(e)` 与 `h_proj(x)` 两个线性后相加，仍为 4 路流。官方 `MTPBlock` 有这些模块。 | 复（2×Norm + 2×GEMM/GEMV + add） | 沿用主模型 TP/EP；MTP 的具体并行切分与 collective 需查证 |
| D33 | 【可选】单层 MTP draft block | `MTPBlock` 继承普通 Block：有一层 mHC + attention + MoE。按官方 config，MTP 的 `layer_id=61`、`compress_ratios[61]=0`，因此它是**纯 SWA 注意力（无 CSA/HCA/compressor/indexer）+ 非 hash MoE**；共享主模型 Embedding 和 LM Head。 | 复（mHC + SWA + MoE） | 同主层：MoE EP 时 Dispatch/Combine；其他按切分 |
| D34 | 【可选】MTP logits / 草稿采样 | MTP 层输出经其 `hc_head`、RMSNorm 和共享 LM Head 得 logits；采样草稿 token。单个 MTP head 可在投机框架中作为 EAGLE 型 draft head 迭代起草多个候选；具体步数、树形/链式策略不在技术报告内。 | 复（HC head + Norm + LM Head + 采样） | 同 LM Head：词表并行可能 AllGather；需查证 |
| D35 | 【可选】投机验证、接受/拒绝与缓存回退 | 目标模型对草稿候选做多 token 前向，比较目标/草稿概率决定接受长度，拒绝时回退到纠正 token；必须同步回滚/截断草稿写入的 SWA KV、CSA/HCA 尾状态与未提交压缩块。这是通用投机流程，**不是报告给出的 V4 专用算子**；生产策略和缓存事务实现需查证。 | 复（多 token 前向 + 接受概率 + 缓存提交/回退） | 沿用目标/草稿并行；具体需查证 |

---

## 3. 适配时最该先确认的边界

1. **CSA 的检索链是真正的复合瓶颈**：`Indexer Q/K 压缩 → FP4 QK → ReLU/head 加权 → BF16 TopK → 每 query 不同索引的 sparse attention`。它既不等于普通 FlashAttention，也不等于普通 MoE TopK；prefill 要为所有 query 保存/生成不同的索引集，decode 要维护独立 Indexer KV、尾状态和跨压缩边界的 TopK。
2. **压缩缓存不是一个普通 paged KV**：论文明确说 hybrid 布局违反了 PagedAttention 的一些基本假设；要同时管理 SWA 环形状态、CSA/HCA 未闭合尾状态、已压缩条目、Indexer 专用缓存，以及 RoPE 维 BF16 + 其余维 FP8 的混合格式。跨设备切分时缓存 ownership 和通信也需单独设计。
3. **mHC 不是加一条 residual**：每层两次、每次都有 flatten/归一化/小投影/Sinkhorn-20/4 路流混合；它带动态参数，不能只在权重加载时静态处理。最终还要 HC Head 才能接普通 RMSNorm + LM Head。
4. **MoE/FP4 需专用专家内核**：routed expert 是 MXFP4 权重 × FP8 激活的 grouped GEMM，配合 hash/学习混合路由和 EP dispatch/combine；shared expert 并不是 FP4，不能把它一并按 routed expert 处理。报告中的 MegaMoE 是把通信、GEMM 和逐元素操作一起重叠，非普通“All-to-All 后调 MoE”。
5. **MTP 的推理接入要单独立项**：技术报告只说明沿用 V3 的 MTP、深度 1；官方开源 `generate.py` 的主循环没有调用 MTP，公开代码只提供了 `MTPBlock`。上表 D32–D35 是由官方模型代码和通用投机解码流程补出的工程推断，验证/拒绝后的压缩尾状态回滚尤其需要查证。

---

## 4. 全景摘要（5 句）

V4-Pro 的主干仍是 Embedding→61 层（mHC + 注意力 + MoE）→Norm/LM Head，但每层把标准残差换成 mHC，把标准注意力换成“HCA/CSA 压缩检索 + 128-token SWA + attention sink”的混合注意力，并把 FFN 换成 1 shared + 384 routed、每 token 6 active 的 MoE，因此真正的适配重点不在常规 GEMM，而在这些复合结构和专用内核。最需要先打通的是 CSA 的逐 token Lightning Indexer（FP4 QK、ReLU 加权、BF16 TopK-1024）到自定义 sparse-attn 的变长 gather/online Softmax/共享 K=V，以及 compressor 在 prefill 的并行分组池化与 decode 的尾状态累积、跨压缩边界更新。其次是 mHC 的 4 路残差流、每子层一次 Sinkhorn-20 和最终 HC Head，以及 MoE 的 hash/学习混合路由、FP4 权重×FP8 激活 Grouped GEMM 与 EP dispatch/combine；这些都不能当成普通 RMSNorm、残差连接或 TopK-MoE 直接套。精度和缓存同样是主要风险：KV 是 RoPE 维 BF16 加其余维 FP8 的异构混合存储，FP4 主要位于 routed experts 与 CSA Indexer 的 QK 路径，原生 FP4 权重也不等于当前硬件上的纯 FP4 GEMM。最后，单层 MTP head 在官方配置中实际是“纯 SWA + MoE”的 draft 侧模块，其投机验证、拒绝后的压缩尾状态/KV 回滚及框架接入不属于技术报告已明确的推理算子，落地前应单列为需查证项。

---

## 5. 依据

- [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence（arXiv:2606.19348）](https://arxiv.org/abs/2606.19348)：§2.1 MoE/MTP、§2.2 mHC、§2.3 CSA/HCA、§3.1 EP Dispatch/Combine 与 MegaMoE、§3.5 KV Cache、§4.2.1 Pro 配置、§5.2.1 FP4 QAT。
- [DeepSeek-V4-Pro 官方 config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/config.json)：层压缩率、维数、expert/Indexer 数量、`num_hash_layers=3`、MTP 层 `compress_ratios[61]=0`。
- [DeepSeek-V4-Pro 官方 inference/model.py](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/inference/model.py)：并行线性层/collective、Compressor、Indexer、Attention、MoE、HC、MTPBlock；它是官方参考实现，不等同于生产极限优化版本。
- [DeepSeek-V4-Pro 官方 inference/kernel.py](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/inference/kernel.py)：`fp8_gemm`、`fp4_gemm`、`sparse_attn`、`hc_split_sinkhorn` 的融合边界与量化方式。
- [DeepSeek-V4-Pro 官方 inference/generate.py](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/inference/generate.py)：官方参考 prefill/decode 主循环与采样；该脚本未接 MTP 投机解码循环。
- [Transformers DeepSeek-V4 文档](https://huggingface.co/docs/transformers/en/model_doc/deepseek_v4)：对 mHC、hash_moe、分组输出投影、SWA/CSA/HCA mask 布局的交叉核对。

# 基于 AI 信道估计的 NR 上行 MIMO 接收机仿真

## 第 1 页 项目标题

标题建议：

基于 AI 信道估计的 5G NR 上行 MIMO 接收机设计与仿真

副标题建议：

面向 PUSCH DM-RS 场景的 2T2R MIMO 多端口信道估计与 BER 对比 (LS / MMSE / AI)

页内要点：

- 研究对象：5G NR 基站侧上行接收机 (2T2R MIMO, 2 layer 空间复用)
- 核心问题：低信噪比、时变信道及多天线多端口场景下，传统估计精度受限
- 目标：利用 AI 对多端口 LS 初始估计进行细化，提升 MIMO 接收性能

讲解词：

本项目围绕 5G NR 上行链路中的基站接收机场景展开，重点关注 PUSCH 传输中的多天线多层信道估计问题。系统按 2 发 2 收、2 层空间复用配置搭建，采用 nonCodebook 预编码，使每一层直接对应一个物理天线端口。传统 LS 估计实现简单，但在低信噪比和复杂时变信道下精度有限；我们在多端口 LS 的基础上引入 AI 残差细化网络，希望在保持系统结构清晰的前提下，进一步改善后续 MIMO 等化和解调性能。

---

## 第 2 页 研究背景与问题定义

标题建议：

MIMO 上行接收机中的关键瓶颈

页内要点：

- PUSCH 数据检测依赖对每个 (Rx, Layer) 的可靠信道估计
- DM-RS 只在部分资源单元上传输，多个层的 DM-RS 通过 CDM/OCC 码分复用
- 每层估计需分别在频域和时域插值，才能恢复整个资源网格
- 信道存在多径、时变、多普勒扩展和空间相关性，估计误差直接影响 MIMO 等化的鲁棒性
- 传统方法在低 SNR + 多层复用场景下更易暴露性能上限

讲解词：

在 MIMO 上行接收机中，数据解调之前必须先完成每个 (接收天线, 发射层) 组合的信道估计。由于 DM-RS 只占据部分资源单元，且不同层的 DM-RS 通过码分覆盖复用在同一 CDM group 内，接收端要先做端口分离，再在频域和时域上插值恢复整张资源网格的信道响应。信道的频选、时选和空间相关性都会通过估计误差传导到后续的 MIMO 等化和解调，最终体现在 BER 指标上，尤其是在 2 层空间复用时更为敏感。

---

## 第 3 页 项目目标

标题建议：

项目目标与技术路线

页内要点：

- 构建完整的 NR 上行 2T2R MIMO 接收机仿真链路
- 以多端口 LS 估计（[K x L x Nrx x Nlayers] 四维张量）作为 AI 网络输入
- 以完美信道响应作为监督标签训练模型
- 对比 LS、简化 MMSE、AI 三种方案在 MIMO 场景下的 NMSE 与 BER 表现

讲解词：

本项目不是单纯训练一个神经网络，而是把网络作为一个模块嵌入到完整的上行 MIMO 接收机链路中。技术路线是：先用多端口 LS 估计得到一个包含所有 (接收天线, 发射层) 组合的四维信道图，然后使用卷积残差网络对这张四维图做细化，最后将细化后的信道估计送入 MIMO MMSE 等化器和 PUSCH 解调器，从而与传统方法进行端到端对比。

---

## 第 4 页 系统总体框架

标题建议：

系统处理流程 (2T2R MIMO)

页内要点：

- 发端：PUSCH 比特生成、2 层调制、资源网格映射 [K x L x 2]、多端口 DM-RS 插入
- 信道：2T2R nrTDLChannel + AWGN
- 收端：多端口 DM-RS 分离、LS 估计 [K x L x 2 x 2]、AI 细化、MIMO MMSE 等化、PUSCH 解调
- 输出指标：NMSE 与 BER

建议配图：

```mermaid
flowchart LR
    A[随机比特] --> B[PUSCH 2 层调制/映射]
    B --> C[多端口 DM-RS 插入]
    C --> D[OFDM 调制 2 端口]
    D --> E[2T2R TDL 信道 + AWGN]
    E --> F[OFDM 解调 2 Rx]
    F --> G[多端口 DM-RS 提取]
    G --> H[LS 信道估计 KxLx2x2]
    H --> I[AI 残差细化]
    H --> J[传统 MMSE 每平面 SVD]
    I --> K[MIMO MMSE 等化 & PUSCH 解调]
    J --> K
    H --> K
    K --> L[BER / NMSE 对比]
```

讲解词：

整个系统从上行比特开始，经 PUSCH 2 层调制和资源网格映射后插入多端口 DM-RS，通过 OFDM 从两个天线端口发射，进入 2 发 2 收的随机 TDL 信道，再叠加噪声。接收端在两根接收天线上完成 OFDM 解调，通过多端口 DM-RS 得到 [K x L x 2 x 2] 的初步 LS 信道估计，然后分别走三条路径：直接使用 LS、经过简化 MMSE 处理、以及用 AI 模型进一步细化，最后统一进入 MIMO MMSE 等化器和 PUSCH 解调模块，输出 BER 与 NMSE 指标。

---

## 第 5 页 数据生成模块

标题建议：

训练与测试数据构建方法 (MIMO)

对应代码：

- [generateULSlot.m](generateULSlot.m)
- [main.m](main.m)

页内要点：

- 使用 `nrCarrierConfig` 和 `nrPUSCHConfig` (`NumLayers=2`, `TransmissionScheme='nonCodebook'`) 构造 2 层 PUSCH
- 使用 `nrPUSCHDMRS` / `nrPUSCHDMRSIndices` 生成两端口的 DM-RS，通过 CDM 复用
- 使用 `nrTDLChannel` 配置 `NumTransmitAntennas=2, NumReceiveAntennas=2`，随机化时延扩展与多普勒
- 使用 `nrPerfectChannelEstimate` 提取 [K x L x Nrx x Ntx] 的完美信道，作为监督标签
- nonCodebook 预编码使 layer i ↔ 天线端口 i，标签与 LS 估计的 layer/tx 维度对齐

讲解词：

数据生成模块是整个 AI 方案的基础。代码中通过 MATLAB 5G Toolbox 配置载波、2 层 PUSCH 和多端口 DM-RS，并将两端口信号送入 2T2R 随机化 TDL 信道。为了保证监督标签的天线维度和网络输入一致，我们采用 nonCodebook 预编码，使每一发射层直接对应一个物理天线端口，然后用完美信道估计函数抽取 [K x L x 2 x 2] 的四维复数信道作为标签。这样网络学习的目标不是比特，而是从 LS 初值恢复更接近真实信道的四维复数响应图。

---

## 第 6 页 LS 初始估计模块

标题建议：

基于多端口 DM-RS 的 LS 信道估计

对应代码：

- [performLSEstimate.m](performLSEstimate.m)

页内要点：

- 使用 `nrChannelEstimate(carrier, rxGrid, dmrsInd, dmrsSym)` 完成多端口 DM-RS 分离与频时插值
- 内部逻辑：在每个 (Rx, Layer) 平面上对 DM-RS 位置执行 $H_{LS}=Y/X$，并做频域/时域插值
- CDM/OCC 码分覆盖由 5G Toolbox 内部自动解码，避免手写多端口 LS 时的错位问题
- 输出为四维复数张量 [K x L x Nrx x Nlayers]
- 可选二维平滑：对每个 (Rx, Layer) 平面独立卷积平滑，抑制高噪声离群点

讲解词：

LS 估计模块在多端口 DM-RS 场景下必须先做端口分离，才能得到每一层对应的信道估计。为了正确处理 CDM/OCC 码分覆盖，我们直接调用 5G Toolbox 提供的 `nrChannelEstimate`，一次性完成端口分离、频域和时域插值，产出 [K x L x 2 x 2] 的四维信道图。这个模块既是传统方案的基线，也是 AI 网络的输入起点，因此在系统中扮演双重角色。

---

## 第 7 页 AI 网络结构

标题建议：

面向 MIMO 的残差细化网络设计

对应代码：

- [main.m](main.m)
- [runAIChannelRefiner.m](runAIChannelRefiner.m)
- [channelToFeature.m](channelToFeature.m) / [featureToChannel.m](featureToChannel.m)

页内要点：

- 输入为 $H \times W \times C$ 的三维特征图，$C = 2 \cdot N_{rx} \cdot N_{layers}$（2T2R 2 层时 $C = 8$）
- 前 $N_{rx} \cdot N_{layers}$ 通道为所有 (Rx, Layer) 的实部，后 $N_{rx} \cdot N_{layers}$ 通道为虚部
- 卷积层同时提取频时相关性与天线/层间空间相关性
- 残差输出学习的是 $\Delta H$，最终结果为 $H_{refined}=H_{LS}+\Delta H$（在共享标准化空间下相加）
- 网络结构对天线/层数可扩展：只需按 $C = 2 \cdot N_{rx} \cdot N_{layers}$ 更新输入/输出层通道数

讲解词：

MIMO 场景下的网络输入不再是单通道复数图，而是一张 $[K, L, 8]$ 的多通道特征图，前四个通道是四个 (Rx, Layer) 对的实部，后四个通道是虚部。这样的排布让二维卷积核可以同时学习频时局部相关性以及天线/层之间的空间相关性。网络仍然采用残差结构：不直接预测完整信道，而是预测 LS 初值的修正量 $\Delta H$，最终结果为 $H_{refined}=H_{LS}+\Delta H$。此外，代码中让输入 $X$ 和标签 $Y$ 共享同一套标准化统计量，保证 skip 连接在标准化空间下的物理含义自洽。

---

## 第 8 页 数据预处理与训练策略

标题建议：

模型训练方法

对应代码：

- [main.m](main.m)

页内要点：

- 训练样本数：400（每样本为一整个 [K x L x 2 x 2] 四维信道图）
- 训练 SNR 范围：-5 dB 到 25 dB
- 每样本随机选择 SNR 和 TDL 信道剖面/时延扩展/多普勒
- 按通道做 z-score 标准化，$X$ 与 $Y$ 共享同一套统计量以维持残差自洽
- 训练/验证集划分比例：80/20
- 优化器：Adam；学习率分段下降；L2 正则化；梯度阈值裁剪；验证集早停
- 网络输入/输出通道数 $C=8$（2T2R 2 层）

讲解词：

为了提升训练稳定性，我们对输入和输出都按通道做 z-score 标准化，推理阶段复用同一统计量以避免训练和测试分布不一致。特别地，MIMO 场景下 $X$ 与 $Y$ 采用共享统计量的方式，让残差 skip 连接在标准化空间下依然满足 $H_{refined}=H_{LS}+\Delta H$ 的物理含义。训练使用 Adam 优化器，并配置学习率分段下降、L2 正则化、梯度阈值和验证集早停机制，以避免过拟合和训练发散。信道模型参数在每个训练样本上都做随机化，进一步增强模型对多种 MIMO 传播环境的泛化能力。

---

## 第 9 页 接收机评估方法

标题建议：

NMSE + BER 双指标对比方案设计

对应代码：

- [testAndCompare.m](testAndCompare.m) — NMSE 评估
- [compareULReceiverAIvsMMSE.m](compareULReceiverAIvsMMSE.m) — BER 评估

页内要点：

- 方案 1：LS 信道估计 + `nrEqualizeMMSE` MIMO 等化 + `nrPUSCHDecode`
- 方案 2：简化 MMSE 信道估计（每 (Rx, Layer) 平面 SVD 维纳滤波）+ 同上
- 方案 3：AI 细化信道估计 + 同上
- NMSE 在整张四维信道张量上计算：$\mathrm{NMSE}=\dfrac{\lVert \hat H - H\rVert^2}{\lVert H \rVert^2}$
- BER：使用 `nrExtractResources` 提取数据 RE，再走 MMSE MIMO 等化 + LLR 硬判决

讲解词：

为了让 AI 的收益从信道估计一直体现到最终接收性能，我们采用两级评估：先用 `testAndCompare.m` 在四维信道张量上计算 NMSE，观察 AI 相对 LS 与 MMSE 的估计精度提升；再用 `compareULReceiverAIvsMMSE.m` 在同一套仿真环境下比较端到端 BER。三种方法使用完全一致的收发数据和 MIMO MMSE 等化器，只替换信道估计模块，这样性能差异可以被集中归因到信道估计本身，避免其它链路因素干扰结论。

---

## 第 10 页 当前实验现象与问题定位

标题建议：

实验结果与问题排查

页内要点：

- 初始 SISO 实验中 BER 长期接近 0.5，说明接收链路存在结构性问题
- 已定位并修复的问题：
  - 通用 QAM 硬判决不能直接替代 PUSCH 解调 → 改用 `nrPUSCHDecode`
  - 手写 LS + 插值对多端口 DM-RS 处理不严谨 → 改用 `nrChannelEstimate`
  - 残差网络中 $X$ 与 $Y$ 分别标准化导致 skip 加法在标准化空间失去物理含义 → 共享统计量
  - 多天线场景下标量 MRC 等化不适用 → 改用 `nrEqualizeMMSE` MIMO 等化
- 后续仍需重点验证同步、定时偏移与噪声方差量纲

讲解词：

在实验排查阶段，最初 SISO 版本曾出现各方法 BER 都接近 50% 的现象，说明接收链路本身存在结构性错误。在向 2T2R MIMO 升级的过程中，我们同步排查并修复了若干问题：接收端解调必须走 PUSCH 专用接口，多端口 DM-RS 分离必须交给 5G Toolbox 而不是手写插值，AI 残差网络中输入与目标必须共享标准化统计量以保证物理含义自洽，MIMO 等化必须用真正的 MMSE 而不是标量 MRC。当前实现已经形成完整的 MIMO 接收链路，后续若 BER 仍有异常，需要继续检查时域同步、定时偏移补偿以及频域每 RE 噪声方差的量纲一致性。

---

## 第 11 页 项目创新点与工程价值

标题建议：

创新点与应用意义

页内要点：

- 将 AI 嵌入标准 NR 上行 MIMO 接收机流程，而非脱离通信链路单独建模
- AI 网络直接以四维信道张量为输入/输出，同时利用频时相关性和天线/层间空间相关性
- 使用完美信道标签监督学习，具备明确物理意义
- 保留 LS 基线与 MMSE 基线，便于在 NMSE 与 BER 两个维度做公平比较
- 参数化设计：仅通过修改 `NumLayers/NumTxAntennas/NumRxAntennas` 即可扩展到其它 MIMO 配置

讲解词：

这个项目的价值不只是训练了一个网络，而是在通信系统框架内明确定义了 AI 模块在 MIMO 接收链路中的位置、输入和输出。网络直接消费和输出四维信道张量，让 MIMO MMSE 等化器可以无缝接续；网络内部的二维卷积也自然同时学到频时相关性和天线/层间的空间相关性。代码基于 `NumLayers/NumTxAntennas/NumRxAntennas` 参数化，将 SISO/SIMO/MIMO 统一在同一套代码路径下，便于后续继续扩展到更大规模的天线阵列或更复杂的接收机结构。

---

## 第 12 页 不足与后续工作

标题建议：

当前不足与未来改进方向

页内要点：

- 当前 MMSE 基线只做逐平面 SVD 维纳滤波，尚未使用真正的信道相关矩阵 $R_{hh}$
- BER 结果对频域每 RE 噪声方差的量纲仍需验证（时域 SNR → 频域 per-RE 转换）
- 可加入同步补偿、信道编码、多用户干扰等更真实模块
- 可扩展到更大规模的 MIMO（4T4R、massive MIMO）以及 codebook 预编码场景
- 可尝试更强的网络结构（如 U-Net、Transformer）或联合信道估计与信号检测方案

讲解词：

目前系统已经具备完整的 2T2R MIMO 上行仿真主框架，但还不是最终版工程接收机。首先，当前 MMSE 基线仅是每 (Rx, Layer) 平面独立 SVD 去噪，尚未使用真正基于信道相关矩阵的 MMSE 估计器；其次，BER 评估链路中频域每 RE 噪声方差的量纲仍需继续核对，以确保等化器输入的噪声先验准确。未来可以进一步加入信道编码、更大规模的天线阵列、码本预编码以及多用户场景，并尝试更强的网络结构（如 U-Net、注意力机制）或联合估计-检测方案，把当前方案扩展为更接近真实基站侧处理链路的系统级方案。

---

## 附录 代码结构对应关系

可在答辩或汇报最后附上：

- [main.m](main.m)：训练主流程、数据预处理、网络构建、模型保存、串联 NMSE 与 BER 评估
- [generateULSlot.m](generateULSlot.m)：2T2R 上行时隙生成、多端口 DM-RS 插入、TDL 信道、四维信道标签提取
- [performLSEstimate.m](performLSEstimate.m)：多端口 DM-RS 分离与 LS 估计（`nrChannelEstimate`）、可选平面平滑
- [performMMSEEstimate.m](performMMSEEstimate.m)：对每 (Rx, Layer) 平面独立做 SVD 奇异值维纳滤波
- [runAIChannelRefiner.m](runAIChannelRefiner.m)：MIMO 模型推理与反标准化
- [channelToFeature.m](channelToFeature.m) / [featureToChannel.m](featureToChannel.m)：四维复数张量与实数特征互转
- [testAndCompare.m](testAndCompare.m)：NMSE 对比评估
- [compareULReceiverAIvsMMSE.m](compareULReceiverAIvsMMSE.m)：MIMO MMSE 等化 + PUSCH 解调 + BER 对比评估

---

## 可直接放在 PPT 尾页的总结

总结建议：

本文基于 5G NR PUSCH DM-RS 构建了一个面向基站上行 2T2R MIMO 接收机的 AI 信道估计框架。系统以多端口 LS 估计得到的四维信道张量作为输入，以完美信道响应为监督标签，利用残差卷积网络完成信道细化，并嵌入 MIMO MMSE 等化和 PUSCH 解调形成完整接收链路，同时从 NMSE 和 BER 两个维度与 LS、MMSE 基线做对比。现阶段已完成从数据生成、模型训练到接收机验证的主框架搭建，代码基于天线/层数参数化，可扩展到更大规模的 MIMO 场景；后续将继续优化接收链路细节与传统基线实现，进一步提升系统性能与实验可信度。
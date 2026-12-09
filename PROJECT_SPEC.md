# Block Harbor 项目规格

面向 CPU 推理与模型运行时工程师。以块行和块列描述稀疏权重，边缘块仅保留有效系数。按校准样例验证阈值裁剪误差，在二进制权重预算内选择访问系数最少的方案。提供转置、仿射和带 ReLU 的链式前向。

## 模块职责

模块都位于 `blockharbor/`。

| 职责 | 模块 |
| --- | --- |
| 导出库的公共接口 | `__init__` |
| 规范密集矩阵并分块裁剪 | `dense`, `partition`, `prune`, `compress` |
| 定义块几何、索引与矩阵表示 | `geometry`, `tile`, `indexing`, `sparse` |
| 检查输入并完成稀疏乘法 | `input_vector`, `block_rows`, `kernel`, `matvec`, `batch` |
| 转置块坐标与内部元素 | `transpose_index` |
| 应用仿射、激活和层形状规则 | `affine`, `bias`, `activation`, `network` |
| 测试候选布局与错误边界 | `reference`, `error`, `candidate`, `constraints`, `layout`, `simulate` |
| 解释访问量、权重预算和稠密对照 | `size`, `effort`, `report`, `expand` |
| 编码和校验权重格式 | `wire_format`, `artifact_reader`, `artifact` |
| 绑定权重 ReLU 重构的节点共同校准与交接续训 | `calibration`, `handoff`, `federated`, `training`, `reconstruction`, `checkpoint` |

## 运行契约

### 块压缩

从 `compress + expand` 进入。展开等于原始矩阵且块数量正确。非矩形记录拒绝。块内零系数与完全零块的存储决策不同。

### 边缘块

从 `compress + multiply` 进入。边角不补入额外列。边缘值数错误拒绝。实际边缘形状必须约束布局和内核索引。

### 稀疏矩阵向量乘

从 `multiply` 进入。只累加真实权重项。输入长度不符拒绝。不存在的块和已存的低幅项不能混为一谈。

### 批量乘法

从 `multiply_batch` 进入。保持原输入顺序且空批可运行。任何一行维数不符整体失败。不同批输入不能更新共享权重。

### 转置乘法

从 `transpose_multiply` 进入。双重转置恢复原布局。向量形状不适用时拒绝。调换块内排列与外部索引必须同步。

### 仿射偏置

从 `Affine.run` 进入。零向量准确体现偏置。偏置维度不符拒绝。块稀疏描述不能省略全零输出行的偏置。

### 布局选择

从 `choose_layout` 进入。业务约束改变胜出布局。无校准输入拒绝。低计算量可能损失校准精度。

### 预算不足

从 `choose_layout` 进入。失败仍公开每个候选成本。负上限拒绝。存在最快候选不代表存在可行布局。

### 权重序列化

从 `export + restore` 进入。工件保持逻辑尺寸与矩阵。截断、尾增数据和魔数错误分别拒绝。错误索引会改变计算结果，即使数值本身正确。

### 多层推理

从 `Network.run` 进入。返回完整批张量。层间形状不合时拒绝。裁剪与激活共同决定下游信号。

### 节点共同校准

从 `ReconstructionModel.step` / `CalibrationCoordinator.update` / `CalibrationSession.run` 进入。编码端 ReLU，重构端复用同一 `Sparse` 权重的转置，两端偏置固定。只有已存储块内的系数槽参与梯度与更新，缺失块位置恒为零。目标为全坐标、全样本平均 MSE，更新为固定学习率的全批量梯度下降。各节点只上送本地样本的梯度和与样本数，协调方按总样本数归一化后单步更新；同一批样本无论怎样划分、各节点计数是否相等，每步后的系数与重构都与集中处理一致（累加使用 `math.fsum`，差异仅浮点舍入）。空批、空总参与、形状或偏置维度不符、非法学习率拒绝。

### 推理入口跟随校准

校准更新后重建同布局 `Sparse`，并把被驱动的 `Affine.weights` 重新绑定到新编码权重与 `transposed` 解码权重；现有 `Network.run` / `Affine.run` / 批量入口因此使用最近一次完成的校准结果。外部传入的两层 `Network` 必须满足解码器形状与系数等于编码器权重的转置，否则拒绝。

### 校准交接

从 `export_handoff` + `restore_handoff`（或 `save_handoff` + `load_handoff`）进入。交接工件内嵌标准权重工件、两端固定偏置、学习率、损失类型与已完成更新数；不含节点原始样本。魔数错误、截断、尾增数据分别拒绝。重载后的模型可立即按交接时权重推理，`Handoff.session(nodes)` 或 `ReconstructionModel.step` 从已完成进度继续；在相同批次序列上的轨迹与未中断的连续校准逐系数一致（双精度工件往返不改变系数）。

## 支持范围

权重工件为定版本的小端格式，存储逻辑字节数可与布局预算对照。系数为双精度，计算访问量是逻辑计数，不代表 CPU 时钟、Python 堆内存或 RSS。布局误差门槛只对给定校准输入有效。部署使用小型 CPU 参考实现，可用于对照其他内核数值与格式。

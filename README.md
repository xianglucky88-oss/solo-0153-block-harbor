# Block Harbor

将密集权重按候选块布局压缩，选择受误差和字节限制的方案，导入具版本的模型产物并执行批量仿射、转置复用和逐层推理。

面向 CPU 推理与模型运行时工程师。以块行和块列描述稀疏权重，边缘块仅保留有效系数。按校准样例验证阈值裁剪误差，在二进制权重预算内选择访问系数最少的方案。提供转置、仿射和带 ReLU 的链式前向。

## Python API

```python
from blockharbor import Affine, Geometry, compress, export, restore

weights = compress(((1, 0, 0), (0, 0, 2)), Geometry(2, 2))
layer = Affine(restore(export(weights)), (0.5, 1))
print(layer.run([(1, 2, 3)]))
```

## 节点共同校准重构模型

待校准模型是块稀疏的绑定权重 ReLU 自编码器：编码端 `h = ReLU(W x + b_enc)`，重构端复用同一份权重的转置 `y = Wᵀ h + b_dec`，两端偏置固定。只有已存储块内的有效系数槽可训练，缺失块的位置恒为零。校准目标是重构均方误差，优化器为全批量梯度下降。

```python
from blockharbor import (Geometry, Network, Affine, compress, CalibrationSession,
                         CalibrationNode, export_handoff, restore_handoff)
from blockharbor.transpose_index import transposed

W0 = compress(((0.9, -0.7, 0, 0.4),
               (0.2,  0.8, -0.5, 0),
               (0.0, -0.3,  0, 0)), Geometry(2, 2))   # 右下角整块缺失
be, bd = (0.1, -0.05, 0.02), (0.05, -0.1, 0.0, 0.08)

# 现有批量推理入口：两层 Network（ReLU 编码 + 转置权重线性重构）
encoder = Affine(W0, be)
decoder = Affine(transposed(W0), bd)
network = Network(((encoder, 'relu'), (decoder, 'linear')))

# 样本留在各节点；各节点样本数可以不同。每次更新聚合各节点的梯度和，
# 按参与样本总数归一化后只走一步，因此任意分配都与集中处理该批样本一致。
nodes = [CalibrationNode(samples[:3]), CalibrationNode(samples[3:])]
session = CalibrationSession(network, nodes, learning_rate=1.0)
session.run(8)

network.run(probe_batch)          # 现有批量推理入口自动使用最近一次校准结果
encoder.weights is session.model.weights
decoder.weights == transposed(session.model.weights)

# 交接工件包含当前权重、固定偏置、校准设置与已完成进度；接手方重载后
# 可直接推理，并从 updates 进度继续校准，轨迹与连续校准完全一致。
blob = session.export_handoff()
handoff = restore_handoff(blob)
handoff.model.run_batch(probe_batch)
successor = handoff.session([CalibrationNode(rest_samples)])
successor.coordinator.run(3)
```

也可以使用集中式入口 `blockharbor.calibrate(W0, samples, ..., steps=n)`，或
`blockharbor.collaborative_calibration(W0, [node_a, node_b], rounds=n)`。
相关别名模块为 `blockharbor.calibration`、`blockharbor.federated`、
`blockharbor.training`、`blockharbor.reconstruction` 与 `blockharbor.handoff`
（`blockharbor.checkpoint` 提供 `export_checkpoint/restore_checkpoint` 等别名）。

一致性契约由 `tests/test_calibration_contract.py` 覆盖：多种不等分划分在
每一步后的系数与重构结果均与集中校准相差不超过浮点误差（实测 ≤ 1 ULP），
交接续训与连续校准逐系数相同。

## Linux 运行方式

需要 Python 3.11.2，依赖均来自标准库。从仓库根目录运行以下命令，编译源码并运行全部示例。

```sh
python3 -m compileall -q blockharbor examples
python3 -B -m examples
```

也可使用 Docker。构建阶段核对 Python 版本并编译包，默认命令运行全部示例。

```sh
docker build -t blockharbor .
docker run --rm --network none blockharbor
```

校准契约的回归测试仅依赖标准库：

```sh
python3 -B -m unittest discover -s tests -v
```

| 场景 | 独立运行 | 预期结果 |
| --- | --- | --- |
| 块压缩 | `python3 -B -m examples compress` | 展开等于原始矩阵且块数量正确 |
| 边缘块 | `python3 -B -m examples tails` | 边角不补入额外列 |
| 稀疏矩阵向量乘 | `python3 -B -m examples matvec` | 只累加真实权重项 |
| 批量乘法 | `python3 -B -m examples batch` | 保持原输入顺序且空批可运行 |
| 转置乘法 | `python3 -B -m examples transpose` | 双重转置恢复原布局 |
| 仿射偏置 | `python3 -B -m examples bias` | 零向量准确体现偏置 |
| 布局选择 | `python3 -B -m examples planning` | 业务约束改变胜出布局 |
| 预算不足 | `python3 -B -m examples reject` | 失败仍公开每个候选成本 |
| 权重序列化 | `python3 -B -m examples artifact` | 工件保持逻辑尺寸与矩阵 |
| 多层推理 | `python3 -B -m examples network` | 返回完整批张量 |
| 节点共同校准 | `python3 -B -m examples calibrate` | 任意划分与集中校准逐更新一致，推理入口跟随最新结果，交接续训一致 |

[项目规格](PROJECT_SPEC.md)

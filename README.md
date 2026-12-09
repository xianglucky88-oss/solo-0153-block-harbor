# Block Harbor

将密集权重按候选块布局压缩，选择受误差和字节限制的方案，导入具版本的模型产物并执行批量仿射、转置复用和逐层推理。

面向 CPU 推理与模型运行时工程师。以块行和块列描述稀疏权重，边缘块仅保留有效系数。按校准样例验证阈值裁剪误差，在二进制权重预算内选择访问系数最少的方案。提供转置、仿射和带 ReLU 的链式前向。

同一份块稀疏权重还可按块行切成多节点分片：每个分片是可独立重载的定版本工件，部署报告说明各候选是否精确保留原权重、整套工件字节数与保留的有效系数槽位总数，并从符合字节额度且精确保留的候选中交付槽位最少的布局。跨分片的单向量、批量与转置乘法按输入组装，分片布局或返回顺序变化都与整份权重推理位一致，边角块不补列。

## Python API

```python
from blockharbor import Affine, Geometry, compress, export, restore

weights = compress(((1, 0, 0), (0, 0, 2)), Geometry(2, 2))
layer = Affine(restore(export(weights)), (0.5, 1))
print(layer.run([(1, 2, 3)]))
```

### 分片部署

```python
from blockharbor import (Geometry, compress, distributed_multiply,
                         distributed_transpose_multiply, export_shards,
                         plan_deployment, restore_shards, uniform_plans)

weights = compress(matrix, Geometry(2, 2))
layouts = [uniform_plans(nodes, len(weights.stripes)) for nodes in (1, 2, 4)]
selected, report = plan_deployment(weights, layouts, budget=200)
if selected is None:
    print(report)          # 每个候选的失败原因
else:
    blobs = export_shards(selected.shards)        # 每个分片可独立 restore
    result = distributed_multiply(selected.shards, input_vector)
    transposed = distributed_transpose_multiply(selected.shards, left_vector)
```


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
| 分片布局规划 | `python3 -B -m examples deploy_plan` | 额度内交付槽位最少且精确保留的布局 |
| 分片工件交付 | `python3 -B -m examples deploy_artifacts` | 分片独立重载后合并恢复整份权重 |
| 分布式乘法 | `python3 -B -m examples distributed` | 顺序无关且与整份权重推理一致 |

[项目规格](PROJECT_SPEC.md)

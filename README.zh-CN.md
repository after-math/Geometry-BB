# Geometry-BB

[English](README.md) · [核心代码](geometry_bb/search.py) · [结果核验](scripts/verify_results.py) · [数据说明](data/README.md)

一张原本分类正确的图，改动多小就能让模型判断出错？搜索到一半时，离当前位置最近的分类边界，可能离原图更远。Geometry-BB 在选择边界时，先估计从原图到各个候选错误区域所需的最小改动。

<p align="center"><img width="570" src="data/boundary_selection.png" alt="当前位置更接近 A，原图更接近 B"></p>

图中，当前位置到 A 和 B 的距离分别为 0.05 和 0.20。换到原图出发，距离变为 0.45 和 0.20。若希望最终图像尽量接近原图，B 值得优先搜索。

## 复核结果

下载仓库后在根目录执行以下命令，只需 Python 标准库。

```bash
python3 scripts/verify_results.py
```

脚本从 184,268 条主实验记录重算 70 行汇总结果，检查每例预算、配对样本和多重比较校正，并用 3,000 条高预算基线记录重建 1,000 个参考距离。标准和鲁棒模型可能使用同一张图，13,162 指模型与输入的组合数。

在每例 100 次传播的预算内，若稳定误判样本与原图的距离不超过该例参考距离的 1.10 倍，就记为达标。参考距离取原版 BB、ALMA 和 FMN 在 2,000 次传播预算下找到的最小稳定距离。该值只作经验参照。

| 方法 | 达标数 | 达标平均传播成本 |
| --- | ---: | ---: |
| Geometry-BB | 865 / 1,000 | 37.314 |
| 预算适配版 BB | 783 / 1,000 | 45.962 |
| 原版 BB | 694 / 1,000 | 46.146 |

未达标样本按完整预算计入成本。一次单图前向或一次标量对输入的梯度计算各计一次传播。与原版 BB 相比，Geometry-BB 的平均达标传播成本少了 19.1%。在标准 ImageNet 模型上独立串行计时，完整一次运行平均耗时分别为 2.010 秒和 1.445 秒。几何求解本身也消耗时间。

![相同传播次数和不同实际耗时下的达标率](data/attainment.png)

## 运行示例

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m geometry_bb.demo
python -m unittest discover -s tests -v
```

示例用解析距离下确界为 0.2 的双像素分类器测试搜索过程，首次运行需要编译 Numba 求解器。实际使用时请传入处于评估模式的本地分类模型和单张 FP32 图片，保留原始像素范围，归一化放进模型内部。

## 重绘图表

```bash
python -m pip install -r requirements-figures.txt
MPLBACKEND=Agg python scripts/plot_figures.py
```

图 3 至图 5 和四张附录图输出到 `outputs/`。仓库包含论文原始几何求解代码、适用于本地运行的单图搜索实现、逐例标量结果和绘图脚本。默认等式投影使用 CPU 求根，与原实验使用的 FP32 投影可能有数值差异。原始图像、模型权重、集群调度代码和六套完整基线运行程序未收录，完整 GPU 实验需要另行准备环境。

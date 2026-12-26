# Characters · 少样本中文手写字生成

给定一位新写者的 **8、16 或 32 个手写字**、对应的标准字和一个目标标准字，生成该写者风格的 64×64 灰度字图。目标字不出现在参考中。当前实验按写者划分数据，验证字表中的字都在训练中出现过。

**当前主线是 [VAE/flow 的纯局部 f9](VAE/flow/README.md)**。冻结的 p0 VAE 把字图编码为 4×8×8 的 latent。模型用目标标准字查询各参考字的局部写法，在 latent 空间生成手写字，再用 p0 解码。

## 从哪里开始

| 任务 | 入口 |
|---|---|
| 准备 HWDB1.0–1.2 灰度字图、标准字和写者划分 | [数据处理](glyphprep/README.md) |
| 了解 p0 的训练与重建误差 | [VAE](VAE/README.md) |
| 训练 w128 或 w256、复用 latent 缓存、恢复检查点 | [f9 运行指南](VAE/flow/README.md) |
| 查看大小模型对照、权重衰减结果和 ETL 数据评估方案 | [f9 基线与后续实验](docs/f9-baselines.md) |
| 了解早期全局与局部联合设计 | [f9 设计记录](VAE/flow/F9_DESIGN.md) |

三次纯局部训练均已完成 100 万步。保留 **w128 100 万步**和**原版 w256 10 万步**的 EMA 作为对照。提高 w256 的权重衰减后，验证 MAE 的后期反弹有所减轻，最低值没有改善。下一步考虑用 ETL9G 和 ETL8G 增加写者多样性，并单独检验减少样本重复次数的效果。两套数据尚未接入。

## 环境与测试

在仓库根目录使用 Python 3.10+。正式训练需准备支持 BF16 的 CUDA 环境，先安装匹配设备的 PyTorch，再安装[项目依赖](requirements.txt)。以下测试可在 CPU 上运行，无需下载字库数据或训练权重。

```sh
python -m pip install -r requirements.txt
python -B -m unittest discover -s VAE/flow/tests -t . -q
```

仓库包含[标准字体](fonts/WenJinMinchoP0-Regular.ttf)和代码。原始及预处理数据放在 `data/`，模型、缓存、日志与生成结果放在 `runs/`，均需在本地另行准备。各训练命令使用独立输出目录。

## 其他路线

- [DiT-flow](DiT-flow/README.md) 在像素空间做条件生成，保留全量、缩小数据集和单作者拟合入口。
- [twist](twist/README.md) 用两位写者的同一个字学习配准与插值。
- [ocr](ocr/README.md) 是早期 3,755 类识别器，覆盖范围小于当前字表。
- [One-DM 技术分析](docs/One-DM-technical-analysis.md) 记录外部实现与早期 Glyph2Hand 的对照。

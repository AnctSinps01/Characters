# 准备中文灰度单字

[项目首页](../README.md) · [f9 训练](../VAE/flow/README.md) · [评测划分](../docs/f9-baselines.md)

从 [CASIA 手写数据库](https://nlpr.ia.ac.cn/databases/handwriting/Download.html) 获取离线单字 GNT，遵循[数据使用说明](https://nlpr.ia.ac.cn/databases/handwriting/Application_form.html)。保留原始灰度和文件名。在仓库根目录执行下面的命令，输出目录须为空或尚未创建。

| 用途 | 数据目录 | 训练 / 验证写者 | 字类 |
|---|---|---:|---:|
| 早期实验、保留原验证组 | `data/prepared` | 216 / 24 | 3,755 |
| f9 基线 | `data/prepared_hwdb1_all` | 970 / 50 | 7,185 |

## 1. 保留早期验证写者

将 HWDB1.1 Train 两个分卷解压到 `data/gnt/`。已有相同划分的 `data/prepared/manifest.json` 时可跳过这一步。

```sh
python -m glyphprep.prepare --gnt-root data/gnt --font fonts/WenJinMinchoP0-Regular.ttf --output data/prepared
```

[prepare_dataset.sh](../scripts/prepare_dataset.sh) 也可自动准备这个子集。脚本结束时提示的是早期像素模型命令。

## 2. 扩展到 HWDB1.0、1.1、1.2

本项目合并三个版本的 Train 和 Test，重新按写者划分，结果不能直接与官方测试集成绩比较。下面假设 `data/gnt_full/` 下按版本和来源存放**全部** GNT，含上一步使用的 1.1 Train，每个文件只放一次。也可给 `--gnt-dirs` 传入多个互不重叠的目录。脚本递归扫描，拒绝同名文件。

```sh
python -m glyphprep.prepare_full --gnt-dirs data/gnt_full --keep-val-from data/prepared/manifest.json --val-total 50 --seed 42 --font fonts/WenJinMinchoP0-Regular.ttf --output data/prepared_hwdb1_all
```

[prepare_full.py](prepare_full.py) 保留原 24 位验证写者的顺序，从新增写者中补足 50 位。省略 `--keep-val-from` 会改变评测划分。基线共得到 3,720,948 张 64×64 灰度图，其中训练集 3,537,598 张。

## 3. 核验与复用

- `manifest.json` 记录字表、写者、标签、划分、过滤统计和字体指纹。先核对写者数、字类数和样本数。
- `writers/*.npy` 按写者保存字图，`standards.npy` 按全局标签索引标准字。训练归一化后白色为 +1，黑色为 −1。
- 预处理数据与 [p0 权重](../VAE/README.md) 分开准备。变更数据、文件时间或权重后，按 [缓存说明](../VAE/flow/README.md) 校验或另建缓存。

扩充数据时先保留灰度，再按写者检查与已有训练、验证集的重叠。ICDAR 2013 离线单字可以单独评估。HWDB2.x 是整页数据，需要另行读取 DGRL 和切字，不能直接传给 GNT 入口。两者均未计入上表。

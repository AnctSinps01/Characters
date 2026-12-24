# f9 手写字生成

在仓库根目录运行以下命令。默认数据目录为 `data/prepared_hwdb1_all`，冻结的 p0 编码器和解码器来自 `runs/VAE/p0-b1e3/last.pt`。训练数据、权重和输出目录需单独准备。每次新训练使用独立的空目录。

## 纯局部模型

每个参考包含一张手写字和同字的标准字。[局部读取模块](paired_local.py) 从目标标准字产生查询，从参考标准字产生键，从手写和标准字的配对特征产生值。每个参考保留 4×4 个位置。训练批次按 6∶3∶1 选择 8、16 或 32 个参考，排除目标字本身。

以下两个配置都从头训练 16 层主干，使用冻结 p0 的后验均值，关闭图像增强并把训练 latent 缓存在显存中。正式训练上限为 1,000,000 步。

### 宽度 128

```sh
python -m VAE.flow.train_f9_small --local-only --noaug-precompute --output runs/flow/f9/local-w128
```

### 宽度 256

宽度 256 沿用同一纯局部配置，只改变主干宽度、注意力头数和前馈层宽度。将下面的代码作为 Python 脚本从仓库根目录执行。

```python
from VAE.flow.train_e2e import run
from VAE.flow.train_f9_small import parse_args

args = parse_args([
    "--local-only", "--noaug-precompute",
    "--output", "runs/flow/f9/local-w256",
])
args.d_model, args.heads, args.ffn = 256, 8, 1024
run(args)
```

在新训练参数中加入 `--bench-steps 100` 可单独测速。使用 `--benchmark-first 100` 会先在副本上测速，随后启动正式训练。

## 检查点和评估

通用入口 [train_f9.py](train_f9.py) 默认从 f8 EMA 初始化带全局通路的模型。`--from-scratch` 只控制初始化。上面的纯局部配置需要显式开启 `--local-only`。

续训时使用完整检查点，恢复模型、优化器、EMA、步数及 latent 归一化统计。通用入口能从检查点还原两种宽度的 f9 训练配置。只对尚未达到训练上限的实验执行续训。

```sh
python -m VAE.flow.train_f9 --resume runs/flow/f9/local-w256/last.pt
```

训练目标是速度场的均方误差。验证记录中的 `val_mae_w2` 是 CFG 2 下，解码图与真迹之间按 0–255 灰度计算的平均绝对误差。`best.pt` 根据 `val_mae_w1` 选择。评测时加载各自的 EMA 和归一化统计，固定参考、写者、目标、噪声和采样设置。对照真迹检查整页笔迹、部件、断笔和粘连。不同模型的墨量也会影响 MAE。

## CPU 测试

```sh
python -B -m unittest discover -s VAE/flow/tests -t . -q
```

# Glyph2Hand · 全量训练

从仓库根目录执行，使用 [HWDB1.1 子集](../../glyphprep/README.md) 和 [像素模型训练器](../TRAINING.md)。新实验请更换输出目录。

## 训练

```bash
python DiT-flow/src/train.py --data data/prepared --output runs/DiT-flow/full --device cuda
```

## 续训

```bash
python DiT-flow/src/train.py --data data/prepared --output runs/DiT-flow/full --resume runs/DiT-flow/full/last.pt --device cuda
```

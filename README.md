# CoSF-Net

CoSF-Net 是面向纵向认知评分预测的时间感知结构–功能协同网络，利用基线脑皮层厚度、功能连接（FC）和临床信息，预测不同随访时间的 ADAS-Cog13 分数，无需后续神经影像观测。

## 模型概述

- **结构–功能协同模块（Structure–Function Collaboration，SFC）**：利用有符号功能连接偏差引导区域皮层结构表征学习，并通过共尾条件读出（co-tail-conditioned readout），将联合形态模式融入脑网络级表征。
- **影像条件弹性时间融合模块（Imaging-Conditioned Elastic Temporal Fusion，IETF）**：结合影像条件弹性时间映射与 Bernstein 多项式基，构建个体化、随时间变化的临床表征，以刻画不同预测时间跨度下的非线性变化和个体差异。
- **预测目标**：输出每条随访记录的 ADAS-Cog13 分数；损失为记录级 L1 损失与时间算子曲率正则项。

当前模型有 5,563 个可训练参数。临床输入由基线年龄、基线 ADAS、诊断分组和性别编码得到，共 9 维。

## 环境

```bash
python -m pip install -r requirements.txt
```

依赖 NumPy、pandas 和 PyTorch。使用 GPU 时需安装与本机 CUDA 环境兼容的 PyTorch；也可通过 `--device cpu` 在 CPU 上运行。

## 数据

通过 `--data` 指定数据目录，目录结构如下：

```text
<data>/
├── patient_split.json
├── development/
│   ├── development_rows.csv
│   └── raw.npz
└── test/
    ├── inputs.csv
    ├── labels.csv
    └── raw.npz
```

`patient_split.json` 固定患者级 train/val/test 划分。`raw.npz` 包含 `subject_ids`、`fc`、`s` 和 `roi_names`；ROI 名称需与 `data/atlas.csv` 对齐。CSV 字段及校验要求见 `data/loader.py`。

预处理统计量仅使用训练集拟合。训练阶段只读取训练集和验证集，按验证集 MAE 选择最佳模型。

## 从头训练与测试

在项目根目录执行。以下命令使用本机已定位的数据路径，其他机器需替换 `--data`：

```bash
python main.py --data D:/pycharm/work2/CoTraj-Net/data --out outputs/scratch_seed42 --seed 42 --epochs 200 --device cuda
python evaluate.py --data D:/pycharm/work2/CoTraj-Net/data --run outputs/scratch_seed42 --out outputs/scratch_seed42_test --device cuda
```

`main.py` 从头初始化模型，不加载预训练权重。默认每批 16 位患者，最多训练 200 轮，早停 patience 为 10、min_delta 为 0.0001。测试时，`--run` 指向本次训练输出目录，加载其中验证集表现最好的权重。

输出目录必须尚不存在；重复运行时请更换 `--out`。

训练输出包括 `model.pt`、预处理文件、`curves.csv`、`val_metrics.csv`、`protocol.json` 和 `result.json`。测试输出包括预测明细、预测锁定记录和 `metrics.csv`。

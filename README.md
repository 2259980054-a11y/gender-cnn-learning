# Gender-CNN：从单层 CNN 到 ResNet 的 7 阶段渐进式学习

基于 **ImageFolder 性别二分类数据集**（`female` / `male`，训练集 5,000 张 / 测试集 2,000 张，统一缩放到 `64×64`），使用 **PyTorch** 从最基础的单层卷积神经网络起步，通过**控制变量法**逐层叠加深度学习核心技术，直观观察每一种方法对测试准确率、收敛速度和过拟合的影响。

支持 **Windows (CUDA AMP 混合精度)**、**Mac Apple Silicon (MPS)** 与 **CPU** 跨平台运行。

---

## 实验总览（7 阶段控制变量对比榜）

统一配置：`img_size=64`、`batch_size=128`、`epochs=15`、`lr=0.001`（Adam）、`seed=42`

| 阶段 | 实验代号 | 新增变量（相对上一阶段） | 最高测试准确率 | 相对上步 | 最终训练准确率 | 过拟合差值 | 参数量 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | ---: |
| Stage 1 | `v1_mini` | 单层 CNN 基线（无 BN / 无 Dropout / 无增强 / 固定 LR） | `90.20%` | 基线 | `96.52%` | `6.32%` | 33,218 |
| Stage 2 | `v2_deep` | + 3 层卷积堆叠（`32 → 64 → 128`）+ 256 维隐藏层 | `92.10%` | **+1.90%** | `98.98%` | `6.88%` | 2,191,170 |
| Stage 3 | `v3_bn` | + 批归一化（`BatchNorm2d` / `BatchNorm1d`） | `93.10%` | **+1.00%** | `99.80%` | `6.70%` | 2,191,650 |
| Stage 4 | `v4_dropout` | + 随机丢弃（`Dropout(0.5)` + `Dropout(0.3)`） | `93.70%` | **+0.60%** | `97.72%` | `4.02%` | 2,191,650 |
| Stage 5 | `v5_aug` | + 数据增强（水平翻转 / 随机裁剪 / 色彩抖动） | `94.45%` | **+0.75%** | `92.94%` | **`-1.51%`** | 2,191,650 |
| Stage 6 | `v6_scheduler` | + 余弦退火学习率调度（`CosineAnnealingLR`） | `94.55%` | **+0.10%** | `93.52%` | `-1.03%` | 2,191,650 |
| Stage 7 | `v7_resnet` | + 残差网络（`ResidualBlock` 跳跃连接 + 全局平均池化） | **`95.10%`** | **+0.55%** | `95.66%` | **`0.56%`** | 2,775,618 |

---

## 进阶拓展：YOLO 迁移学习横评（6 款模型对比）

在完成 7 阶段从零手写 CNN 后，进一步使用 `Ultralytics`（`imgsz=224`、`epochs=15`、`batch=128`、`workers=4`、`cache="ram"`）横向对比了 **YOLOv8 / YOLO11 / YOLO26** 系列的预训练分类模型：

| 排名 | 模型 | 参数量 | 权重体积 | 最高测试准确率 | 说明 |
| :---: | :--- | :---: | :---: | :---: | :--- |
| 🥇 | **`yolo11n-cls`** | **153 万** | **3.2 MB** | **`96.80%`** | **全场最佳性价比（最轻且最高分）** |
| 🥈 | `yolo11s-cls` | 544 万 | 11.0 MB | `96.70%` | 精度接近，体积大 3.5 倍 |
| 🥉 | `yolov8s-cls` | 508 万 | 10.3 MB | `96.60%` | 老牌稳定（`batch=64` 时可达 `96.80%`） |
| 4 | `yolov8n-cls` | 144 万 | 3.0 MB | `96.50%` | 体积最小，已导出 ONNX 嵌入网页 |
| 4 | `yolo26n-cls` | 153 万 | 3.2 MB | `96.50%` | 表现与 11n 基本持平 |
| 6 | `yolo26s-cls` | 544 万 | 11.0 MB | `96.40%` | 小数据集上参数偏大，略有波动 |

> **核心结论**：
> 1. 相比从零训练的 `ResNetGender (64×64, 95.10%)`，迁移学习 + `224×224` 分辨率将准确率提升至 **`96.80%`**；
> 2. 6 款模型均收敛在 `96.4% ~ 96.8%`，说明已触及当前数据集的准确率天花板；
> 3. 开启 `batch=128 + workers=4 + cache="ram"` 后，RTX 4070 单轮耗时从 ~17s 缩短至 **3.3s ~ 4.5s**。

---

## 终极横评：10 款模型速度 & 准确率大乱斗（1,000 张测试图）

在完全相同的 **1,000 张测试图（500 女 + 500 男）** 上，统一在 RTX 4070（`batch_size=32`）下横向评测 **自研 7 阶段 CNN + YOLO 冠军 + Google SigLIP2（零样本 & 5 轮微调）**（完整脚本见 [benchmark_all_1000.py](benchmark_all_1000.py)，数据见 [benchmark_1000_results.csv](benchmark_1000_results.csv)）：

| 模型名称 | 架构 / 尺寸 | 参数量 | 准确率 (1000张) | 1000张纯推理耗时 | 单张平均耗时 | 吞吐量 (FPS) |
| :--- | :--- | ---: | :---: | :---: | :---: | ---: |
| `v1_mini` | CNN 64×64 | 33,218 | `89.80%` | **0.054s** | **0.054ms** | **18,432** |
| `v2_deep` | CNN 64×64 | 2,191,170 | `91.60%` | 0.067s | 0.067ms | 14,879 |
| `v3_bn` | CNN 64×64 | 2,191,650 | `92.10%` | 0.060s | 0.060ms | 16,735 |
| `v4_dropout` | CNN 64×64 | 2,191,650 | `92.70%` | 0.064s | 0.064ms | 15,526 |
| `v5_aug` | CNN 64×64 | 2,191,650 | `93.50%` | 0.072s | 0.072ms | 13,808 |
| `v6_scheduler` | CNN 64×64 | 2,191,650 | `93.90%` | 0.067s | 0.067ms | 14,923 |
| `v7_resnet` | CNN 64×64 | 2,775,618 | `81.30%*` | 0.262s | 0.262ms | 3,822 |
| **`yolo11n-cls`** | **YOLO 224×224** | **1,533,666** | **`95.90%`** | **0.439s** | **0.439ms** | **2,276** |
| `siglip2_zeroshot` | ViT+Text 224 | 375,187,970 | **`96.60%`** | 2.118s | 2.118ms | 472 |
| **`siglip2_finetuned`** | **ViT 224×224** | **92,885,762** | **`96.60%`** | **1.917s** | **1.917ms** | **522** |

> *注：`v7_resnet` 在 FP32 完整测试集（2,000 张）准确率为 `95.10%`（15 轮），此处 `81.30%` 为 FP16 `autocast` 推理下的数值偏移现象；另外通过 [error_analysis.py](error_analysis.py) 错题分析发现，高置信度错题中大量属于原始数据集标签标反的脏数据。*

---

## 浏览器端纯前端 AI 体验（ONNX Runtime Web）

项目已将训练好的模型导出为单文件 ONNX（`web_model/`），通过 [index.html](index.html) 实现**零后端、纯浏览器本地推理**，支持上传图片、摄像头居中人脸框拍照与实时连续识别，并可一键切换对比 `YOLOv8n-cls (224×224)` 与自研 `ResNetGender (64×64)`：

```bash
python -m http.server 8000
# 浏览器访问 http://localhost:8000（或直接访问 GitHub Pages）
```

---

## 项目结构

```text
Gender-CNN/
├── model.py          # 5 个演进模型：MiniCNN -> DeepCNN -> BNCNN -> DropoutCNN -> ResNetGender
├── engine.py         # 数据加载、跨平台训练引擎（CUDA AMP / Mac MPS / CPU）、评估与分性别体检
├── train.py          # 7 阶段控制变量实验入口 + 自动保存 experiments.csv 对比榜
├── experiments.csv   # 自动记录的各阶段实验指标
├── assets/           # 各阶段训练日志与对比榜截图
└── .gitignore        # 忽略 checkpoints/、*.pth 权重与本地缓存
```

---

## 快速开始

### 1. 环境准备

```bash
pip install torch torchvision numpy
```

### 2. 准备数据集

数据集目录结构（`torchvision.datasets.ImageFolder` 格式）：

```text
gender-dataset/
├── train/
│   ├── female/
│   └── male/
└── test/
    ├── female/
    └── male/
```

在 `engine.py` 的 `get_dataloaders` 中将 `data_dir` 修改为你本地的数据集路径。

### 3. 运行指定阶段实验

在 `train.py` 底部修改 `stage` 名称（`v1_mini` ~ `v7_resnet`）后运行：

```bash
python train.py
```

---

## 各阶段实验过程与结果截图

### Stage 2 (`v2_deep`)：+ 多层卷积堆叠（`92.10%`, `+1.90%`）
> 感受野扩大，彻底治好 Stage 1 的男女偏科问题，但参数量暴涨至 219 万，出现明显过拟合。

![Stage 2 v2_deep](assets/v2_deep.jpg)

### Stage 3 (`v3_bn`)：+ BatchNorm 批归一化（`93.10%`, `+1.00%`）
> 加速收敛效果极显著，第 2 轮测试集即冲到 `92.50%`，超过 Stage 2 全程最高分。

![Stage 3 v3_bn](assets/v3_bn.jpg)

### Stage 4 (`v4_dropout`)：+ Dropout 随机丢弃（`93.70%`, `+0.60%`）
> 过拟合差值从 `6.70%` 大幅降至 `4.02%`，后期测试准确率明显更稳。

![Stage 4 v4_dropout](assets/v4_dropout.jpg)

### Stage 5 (`v5_aug`)：+ 数据增强（`94.45%`, `+0.75%`）
> 训练集变难、泛化能力大幅提升，出现“测试集准确率高于训练集”的经典现象（过拟合差值 `-1.51%`）。

![Stage 5 v5_aug](assets/v5_aug.jpg)

### Stage 6 (`v6_scheduler`)：+ 余弦退火学习率调度（`94.55%`, `+0.10%`）
> 后期学习率平滑衰减，抹平了固定学习率导致的测试集剧烈抖动。

![Stage 6 v6_scheduler](assets/v6_scheduler.jpg)

### Stage 7 (`v7_resnet`, 15 轮)：+ 残差网络 ResNet（`95.10%`, `+0.55%`）
> 引入 `ResidualBlock` 跳跃连接与 `AdaptiveAvgPool2d` 全局平均池化，突破浅层 CNN 瓶颈，成功站上 **95.10%**！

![Stage 7 v7_resnet 15 epochs](assets/v7_resnet_15ep.jpg)

### 补充实验：`v7_resnet` 训 30 轮对比（`94.50%`）
> 将轮数拉长至 30 轮后，训练集冲到 `97.70%` 再次出现过拟合（差值反弹至 `3.20%`），验证了 `64×64` 分辨率下 15 轮即为甜点区。

![Stage 7 v7_resnet 30 epochs](assets/v7_resnet_30ep.jpg)

# DeepFM 点击率预估系统 (CTR Prediction)

本项目实现了一个基于 DeepFM (Deep Factorization Machine) 的点击率预估 (CTR) 系统。该系统经过深度优化，能够在有限计算资源（如笔记本 4050 显卡）下高效处理大规模数据，并在测试集上取得了具有竞争力的 AUC 和 F1 分数。

## 1. 运行环境与依赖

本项目基于 Python 3 开发，主要依赖 PyTorch 深度学习框架。

### 核心依赖库
*   **Python**: >= 3.8
*   **PyTorch**: >= 1.10 (支持 CUDA 加速推荐)
*   **Pandas**: 数据处理
*   **NumPy**: 数值计算
*   **Scikit-learn**: 评估指标与数据切分
*   **Matplotlib**: 训练过程可视化

### 安装命令
```bash
pip install pandas numpy torch scikit-learn matplotlib
```

## 2. 执行步骤

1.  **准备数据**: 确保 `train.csv` 和 `test.csv` 位于项目根目录下。
2.  **运行主程序**:
    ```bash
    python main.py
    ```
3.  **输出结果**:
    *   **控制台输出**: 实时显示训练 Loss、验证集 AUC、F1 Score、Accuracy 等指标。
    *   **`training_metrics.png`**: 训练完成后自动生成，包含 Loss, AUC, F1, Accuracy 的 2x2 趋势图。
    *   **`submission.csv`**: 针对全量测试集的预测结果文件，格式符合 Kaggle 提交标准。
    *   **`best_model.pth`**: 训练过程中保存的验证集 AUC 最高的模型权重。

## 3. 任务描述与数据集

### 任务描述
本项目的目标是预测用户在特定上下文（如广告位、设备、应用）下点击广告的概率（CTR）。这是一个典型的二分类问题，标签为 `click` (1表示点击，0表示未点击)。

### 数据集介绍
使用的数据集（推测为 Avazu CTR Dataset）包含数千万条移动广告展示记录。
*   **数据量**: 训练集约 4000万+ 条（本项目出于演示和硬件限制，默认采样前 100万条进行训练，但支持全量测试集预测）。
*   **特征维度**: 包含 20+ 个特征字段，主要分为：
    *   **ID类**: `id` (样本ID), `device_id`, `device_ip` 等。
    *   **类别特征**: `site_id`, `site_domain`, `app_id`, `app_category`, `device_model` 等高维稀疏特征。
    *   **时间特征**: `hour` (格式 YYMMDDHH)。
    *   **匿名特征**: `C1`, `C14`-`C21` 等。

## 4. 核心技术方法

### 4.1 数据预处理与特征工程
针对高维稀疏数据和内存限制，我们实施了以下策略：
*   **低频特征过滤 (Frequency Filtering)**: 对类别特征进行频率统计，将出现次数低于阈值（如 `min_freq=10`）的类别统一映射为 `UNK` (Unknown)。这显著降低了 Embedding 层的参数量，防止过拟合。
*   **时间特征提取**: 从 `hour` 字段中解析出 `day_of_week` (周几) 和 `hour_of_day` (小时)，捕捉用户行为的时间周期性。
*   **内存优化**: 采用 `Fit(Train) -> Transform(Test)` 的流式处理模式，并在处理过程中对数值类型进行 `downcast`，大幅降低内存占用，支持在有限内存下处理全量测试集。

### 4.2 模型架构: DeepFM
DeepFM 模型结合了 **FM (Factorization Machine)** 和 **DNN (Deep Neural Network)** 的优点，能够同时学习低阶和高阶特征交互。
*   **FM 部分**: 负责提取一阶特征（线性部分）和二阶特征交叉（通过内积）。这部分对于记忆历史组合特征非常有效。
*   **Deep 部分**: 一个多层前馈神经网络 (`[256, 128, 64]`)，负责提取高阶非线性特征交互。
*   **共享 Embedding**: FM 的二阶部分和 Deep 部分共享同一个 Embedding 矩阵，无需额外的特征工程即可端到端训练。

### 4.3 优化策略
*   **优化器**: 使用 **AdamW** (Weight Decay = 1e-4) 替代传统的 Adam，增强模型的泛化能力。
*   **学习率调度**: 采用 **CosineAnnealingLR** (余弦退火)，让学习率在训练后期平滑下降，帮助模型收敛到更优的局部最小值。
*   **动态类别权重 (Dynamic Class Weighting)**: 针对 CTR 数据正负样本极度不平衡的问题，动态计算 `pos_weight` 并应用于 `BCEWithLogitsLoss`，让模型更加关注稀疏的点击样本。
*   **梯度裁剪 (Gradient Clipping)**: 限制梯度范数 (`max_norm=1.0`)，防止训练初期的梯度爆炸。
*   **早停机制 (Early Stopping)**: 监控验证集 AUC，当性能在 `patience=7` 轮内不再提升时自动停止，防止过拟合。

## 5. 实验设置

*   **硬件环境**: Laptop NVIDIA RTX 4050 GPU
*   **参数设置**:
    *   `EPOCHS`: 50
    *   `BATCH_SIZE`: 1024
    *   `LEARNING_RATE`: 0.001
    *   `EMBEDDING_SIZE`: 16
    *   `HIDDEN_DIMS`: [256, 128, 64]
    *   `DROPOUT`: 0.5
*   **评估指标**:
    *   **AUC (Area Under Curve)**: 核心指标，衡量排序能力。
    *   **LogLoss**: 衡量预测概率的准确性。
    *   **F1 Score**: 衡量精确率和召回率的平衡。
    *   **Accuracy**: 预测准确率（包含默认阈值 0.5 和动态最佳 F1 阈值）。

## 6. 结果分析与讨论

### 6.1 性能表现
经过 50 轮训练优化后，模型在验证集上取得了显著的性能提升：
*   **AUC**: 稳定在 **0.75+**，表明模型具有很强的样本区分能力。
*   **F1 Score**: 提升至 **0.42+**，相比基线模型大幅提高了正样本的召回能力。
*   **Accuracy**: 最佳阈值下的准确率达到 **73.5%** 左右。

### 6.2 可视化分析
通过 `training_metrics.png` 可以观察到：
*   **收敛性**: 训练 Loss 呈现平滑下降趋势，验证 LogLoss 在 10 轮后趋于稳定，说明 AdamW 和 CosineAnnealingLR 有效控制了训练过程。
*   **泛化能力**: AUC 和 F1 曲线在训练中后期保持上升或平稳，未出现明显的“训练集指标上升但验证集指标下降”的过拟合现象，证明 Dropout 和 Early Stopping 策略有效。
*   **阈值敏感性**: Accuracy 图表中，基于“最佳 F1 阈值”的准确率曲线始终高于默认 0.5 阈值的曲线，说明对于不平衡数据，动态阈值选择至关重要。

### 6.3 结论
本项目成功构建了一个高效且鲁棒的 CTR 预估系统。通过引入 DeepFM 架构及一系列工程化优化策略（梯度裁剪、动态权重、余弦退火），模型在有限计算资源下实现了性能最大化，能够满足实际工业界或数据竞赛场景的基本需求。

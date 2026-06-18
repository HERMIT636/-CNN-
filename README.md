# 猫狗图像分类（CNN）

基于 PyTorch 从零构建卷积神经网络，实现猫狗二分类。

## 环境安装

```bash
pip install -e .
```

## 使用方法

### 训练模型
```bash
python cat_dog_classifier.py
```

### 单张图片预测
```bash
python predict.py <图片路径>
```

### 启动 Web Demo
```bash
python app.py
```

## 项目结构

| 文件 | 说明 |
|------|------|
| cat_dog_classifier.py | 训练脚本（数据加载→训练→评估→可视化） |
| predict.py | 命令行推理脚本 |
| app.py | Gradio Web 交互页面 |
| pyproject.toml | 项目依赖 |
| model.pth | 训练好的模型权重 |
| training_curves.png | 训练过程 Loss / Accuracy 曲线 |
| prediction_samples.png | 预测样本可视化 |

## 效果

- 数据集: 猫狗各约 700 张，共 ~1400 张（80% 训练 / 20% 测试）
- 模型: 4 层 CNN（Conv→BN→ReLU→Pooling），通道 64→128→256→512
- 早停机制 + 最佳模型 Checkpoint
- 测试集准确率: **79%**
- 精确率: 0.79 / 召回率: 0.79 / F1: 0.79

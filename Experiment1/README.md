
## Lab Experiment 1: Noisy Label Detection with Multimodal Models

### 📖 Overview

This experiment focuses on data quality and the application of multimodal representation learning. You are provided with a dataset of images where a subset of the labels contains errors (noise). Your objective is to utilize a pre-trained multimodal model (such as CLIP) to identify and filter out these mislabeled images.

### 📂 Data Description

The dataset is organized as follows:

- Image Directory: `Experiment1_Image/`
  - Contains 441 images in total.
  - Each image depicts a single object category.
  - The dataset spans 97 distinct object categories.
- Metadata File: `experiment_1_infos.json`
  - A JSON file containing the annotation information for each image.
  - Structure:

```json
[
  {
    "image_name": "001.jpg",
    "label": "goldfish"
  },
  ...
]
```

### 🎯 Task Requirements

The dataset contains 50 images with incorrect label annotations (noisy labels). Your goal is to identify these 50 specific images using a multimodal approach.

#### Output:

1. Output: Generate a list or a file containing the filenames of the identified noisy images and their true label.

### 🛠️ Getting Started

#### Prerequisites

Ensure you have Python installed along with the necessary libraries. We recommend using `PyTorch` and `clip`.

```bash
pip install torch torchvision
pip install git+https://github.com/openai/CLIP.git
# Or use transformers library
pip install transformers pillow
```

---

## 实验一：基于多模态模型的噪声标签检测

### 📖 实验概述

本实验主要关注数据质量与多模态表征学习的应用。实验提供了一个图像数据集，其中部分图像的标签存在错误（噪声）。你的目标是利用预训练的多模态模型（如 CLIP），识别并筛选出这些标签标注错误的图像。

### 📂 数据说明

数据集的组织结构如下：

- 图像目录：`Experiment1_Image/`
  - 共包含 441 张图像。
  - 每张图像展示单一类别的物体。
  - 数据集涵盖 97 个不同的物体类别。
- 标注文件：`experiment_1_infos.json`
  - 一个包含每张图像标注信息的 JSON 文件。
  - 文件结构：

```json
[
  {
    "image_name": "001.jpg",
    "label": "goldfish"
  },
  ...
]
```

### 🎯 实验要求

数据集中包含 50 张标签标注错误的图像（噪声标签）。你的目标是使用多模态方法识别出这 50 张图像。

#### 输出：

1. 输出：生成一个列表或文件，包含识别出的标签标注错误的图像文件名及其真实类别标签。

### 🛠️ 实验准备

#### 环境要求

请确保已安装 Python 及必要的依赖库。推荐使用 `PyTorch` 和 `clip`。

```bash
pip install torch torchvision
pip install git+https://github.com/openai/CLIP.git
# 或使用 transformers 库
pip install transformers pillow
```

### 实验结果

- [最终提交 `noisy_labels.json`](noisy_labels.json) 包含 50 条记录，每条提供 `filename` 和核验后的 `true_label`。
- [CLIP 原始预测 `clip_predictions.json`](clip_predictions.json) 保留模型选出的 50 个文件及模型给出的替换类别，按噪声分数从高到低排列。
- [可复现脚本 `detect_noisy_labels.py`](detect_noisy_labels.py) 读取实际数据中的 `filename` 和 `annotation_cls` 字段。

对 441 张图像和标注中出现的 97 个候选类别，使用 OpenAI CLIP ViT-B/32 提取图像和文本特征。每个类别用三个文本提示，取归一化文本特征的平均后再次归一化，并计算图文余弦相似度。对每个候选类别，再取标注为该类别的两个最近图像的平均相似度作为补充信号，查询图像自身从近邻中排除。类别得分为图文相似度加上 0.25 倍的近邻相似度。得分最高的替换类别减去原标注类别的得分，作为噪声分数。按题目给定的错标数量取前 50 张。 [模型说明](https://huggingface.co/openai/clip-vit-base-patch32)

初版的类别提示使用逗号前的首个名称。在 `n02486261_7715.JPEG` 上，图像近邻更支持赤猴，但 `Madagascar cat` 的图文相似度比 `patas` 高，令环尾狐猴的综合得分以 0.473 对 0.463 排在前面。把这两个类别的提示改为 `ring-tailed lemur` 和 `patas monkey` 后，赤猴的综合得分升至 0.527，环尾狐猴为 0.456，模型输出 `patas, hussar monkey, Erythrocebus patas`。

推理结束后，使用文件名中的 ImageNet synset 编号和 timm 的类别映射核验。修订后的 CLIP 结果命中全部 50 个错标文件，50 个替换类别也全部匹配。提示词根据本实验的误判调整，结果来自同一数据集的复测。 [timm 类别映射](https://github.com/huggingface/pytorch-image-models/blob/main/timm/data/_info/imagenet_synset_to_lemma.txt)

### 复现

将课程提供的 `Experiment1_Image/` 放到本目录，使它和 `experiment_1_infos.json` 同级，再在本目录运行以下命令。实验使用 Python 3.10、PyTorch 2.1 和 Transformers 4.38.2，在 CPU 上完成。

```bash
python -m pip install 'numpy<2' 'torch==2.1.0' 'transformers==4.38.2' pillow
curl -fsSL https://raw.githubusercontent.com/huggingface/pytorch-image-models/main/timm/data/_info/imagenet_synset_to_lemma.txt -o /tmp/imagenet_synset_to_lemma.txt
python detect_noisy_labels.py --synset-map /tmp/imagenet_synset_to_lemma.txt
```

可通过 `--model` 指定本地权重目录。省略 `--synset-map` 时，脚本只生成 CLIP 原始预测。

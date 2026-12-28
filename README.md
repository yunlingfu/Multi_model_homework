# 多模态课程作业

- [作业一：多模态噪声标签检测](Experiment1/) · [50 条修正结果](Experiment1/noisy_labels.json)
- [作业二：本地 AI 文献与图像管理助手](#作业二)
- [两份作业的运行结果（文字版）](demo/results.md)

## 作业二

这个 Python 项目把本地论文和图片变成可按内容检索的资料库。文献检索返回文件、最佳匹配页和原文片段，也能只列出文件路径。整理命令按指定主题将单篇或批量 PDF 移入主题目录，并同步更新索引。图片库支持中英文描述检索。

### 安装与运行环境

建议 Python 3.10–3.12、8 GB 内存，CPU 即可运行。首次使用需要获取模型。权重就绪后，PDF 解析、推理、索引和搜索均可离线完成。以下命令从本仓库根目录运行。

```bash
python -m venv .venv
source .venv/bin/activate                   # Windows PowerShell 用 .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py --help
```

本次演示数据位于 `/mnt/data1/lezh/multi_model`，其中 `papers/` 有实验指定的 50 篇 PDF，`coco128/images/train2017/` 有全部 128 张图，`models/` 有本地模型。迁移到其他机器时，可用任意本地目录，或按清单从 `https://arxiv.org/pdf/<id>` 下载论文。模型权重和测试数据保存在本地数据目录。 [50 篇论文的 arXiv 编号](demo/arxiv_ids.txt) · [COCO128 下载](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip)

```bash
export MM_DATA_DIR=/mnt/data1/lezh/multi_model
export MM_DB="$MM_DATA_DIR/index.sqlite3"
export HF_HUB_OFFLINE=1
```

`MM_DATA_DIR` 会查找该目录的 `models/e5`、`models/clip-vit-base-patch32` 和 `models/clip-multilingual`。首次通过 Hugging Face 下载模型时可省略 `HF_HUB_OFFLINE`。`MM_TEXT_MODEL`、`MM_CLIP_MODEL` 和 `MM_IMAGE_TEXT_MODEL` 可分别指定本地模型目录或 Hugging Face ID。替换模型需保持对应架构和处理接口，图像编码器和多语言文本编码器还需共享同一嵌入空间。`MM_DEVICE=cpu` 可指定 CPU，`MM_THREADS` 可调整 CPU 线程数。数据库默认位于当前目录的 `.multimodal/index.sqlite3`，也可用 `python main.py --db PATH <命令>` 指定。

### 命令行用法

```bash
# 建立或增量更新论文和图片索引
python main.py index_papers "$MM_DATA_DIR/papers"
python main.py index_images "$MM_DATA_DIR/coco128/images/train2017"

# 中文或英文语义查询，返回每篇论文最相关的页和原文片段
python main.py search_paper 'Transformer 的核心架构是什么？' --top-k 3
python main.py search_paper 'policy gradient with a clipped objective' --top-k 5 --files-only

# 以文搜图，两种语言共用一个图像索引
python main.py search_image '一张有长颈鹿的照片' --top-k 3
python main.py search_image 'a photo of a dog' --top-k 3

# 单篇归档到源文件同级的主题目录，先预览再执行
python main.py add_paper ./incoming/Transformer.pdf --topics 'CV,NLP,RL' --dry-run
python main.py add_paper ./incoming/Transformer.pdf --topics 'CV,NLP,RL'

# 递归扫描，归档到 ./inbox 下的主题目录
python main.py organize_papers ./inbox --topics 'CV,NLP,RL,Multimodal,Generation,Robotics' --dry-run
python main.py organize_papers ./inbox --topics 'CV,NLP,RL,Multimodal,Generation,Robotics'
```

- 整理命令实际移动源 PDF，建议先预览。遇到同名文件时自动添加 `(2)` 等后缀。桌面快捷方式和符号链接不会作为待整理文件处理。
- 主题参数可写成 `目录名=主题描述`，例如 `--topics '教育=机器学习教学与课程设计,材料=电池材料与电化学'`。`CV`、`NLP`、`RL`、`Multimodal`、`Generation`、`Robotics` 内置了主题描述。
- `--files-only` 只输出每行一个文件路径。已修改的文件需重建其索引，未变动的文件会复用向量。扫描版 PDF 需先 OCR，损坏、加密或无文本的 PDF 会显示失败原因。

### 技术设计

| 环节 | 实现 |
| --- | --- |
| PDF 与语义搜索 | pypdf 按页提取文本，长页切成重叠片段。多语言 E5-small 将查询与片段编码成归一化向量。论文排名兼顾最佳匹配片段（75%）和开头两个片段中较高的分数（25%），以降低仅在正文偶尔提及查询主题的文献排名。 |
| 论文分类 | 用 E5 比较主题描述与论文开头两个片段的相似度，选择最高分主题。分数是余弦相似度，适合比较排序。 |
| 图像搜索 | CLIP ViT-B/32 编码图片及英文查询，多语言蒸馏版 CLIP 编码中文等非 ASCII 查询。两条查询路径与同一组图像向量做余弦匹配。 |
| 持久化 | SQLite 保存文件元数据、页码、片段和向量，NumPy 对向量精确计算余弦相似度。文件移动后同步更新索引路径。 |

[多语言 E5 模型](https://huggingface.co/intfloat/multilingual-e5-small) · [OpenAI CLIP 模型](https://huggingface.co/openai/clip-vit-base-patch32) · [多语言 CLIP 模型](https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1)

### 运行演示

演示用本地模型在 CPU 上运行。索引覆盖题目附录中的 50 篇论文和完整的 128 张 COCO128 图片。论文归档使用原论文的副本。

**论文索引与语义搜索**。中英文查询均可显示页码和原文片段，`--files-only` 示例只返回文件路径。

![论文索引与检索的终端截图](demo/papers.png)

**单篇与批量归档**。Transformer 和 BERT 进入 NLP，ResNet 进入 CV，PPO 进入 RL，CLIP 进入 Multimodal。

![单篇与批量归档的终端截图](demo/archive.png)

**以文搜图**。中文长颈鹿查询的前两张均含长颈鹿，英文狗照片查询的前三张均含狗，以 COCO128 标注核验这些示例结果。检索过程只读取图片，没有使用 COCO128 的类别标注。

![中英文以文搜图的终端截图](demo/images.png)

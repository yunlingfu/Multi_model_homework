# 实验运行结果（文字版）

## 实验一 · 错标检测

共处理 441 张图片。CLIP 找到的 50 张错标图片及其 50 个替换类别均通过核验。

| 文件名 | 原标注 | 修正后 |
| --- | --- | --- |
| `n01498041_7801.JPEG` | Ibizan hound, Ibizan Podenco | stingray |
| `n01753488_6703.JPEG` | Newfoundland, Newfoundland dog | horned viper, cerastes, sand viper, horned asp, Cerastes cornutus |
| `n02486261_7715.JPEG` | parachute, chute | patas, hussar monkey, Erythrocebus patas |

[完整 50 条修正结果](../Experiment1/noisy_labels.json)

## 实验二 · 论文与图像管理

演示使用 50 篇论文与 128 张 COCO128 图片。下面的索引命令在第一次索引完成后再次运行，因此显示从缓存复用的文件数。

### 论文索引与语义检索

```text
$ python main.py index_papers "$MM_DATA_DIR/papers"
Indexed: 0 | cached: 50 | failed: 0

$ python main.py search_paper 'Transformer 的核心架构是什么？' --top-k 1
1. [0.821 | page 10] /mnt/data1/lezh/multi_model/papers/1706.03762.pdf
   embles. We are excited about the future of attention-based models and plan to apply them to other tasks. We plan to extend the Transformer to problems involving input and output modalities other than text and t…

$ python main.py search_paper 'What is the core architecture of the Transformer?' --top-k 1
1. [0.850 | page 3] /mnt/data1/lezh/multi_model/papers/1706.03762.pdf
   Figure 1: The Transformer - model architecture. The Transformer follows this overall architecture using stacked self-attention and point-wise, fully connected layers for both the encoder and decoder, shown in t…

$ python main.py search_paper 'policy gradient with a clipped surrogate objective' --top-k 3 --files-only
/mnt/data1/lezh/multi_model/papers/1707.06347.pdf
/mnt/data1/lezh/multi_model/papers/2605.30280.pdf
/mnt/data1/lezh/multi_model/papers/1801.01290.pdf
```

### 单篇和批量归档

```text
$ python main.py add_paper add/Transformer.pdf --topics CV,NLP,RL
Archived Transformer.pdf -> NLP/Transformer.pdf  (0.834)
Processed: 1 | failed: 0

$ python main.py organize_papers inbox --topics CV,NLP,RL,Multimodal
Archived BERT.pdf -> NLP/BERT.pdf  (0.848)
Archived CLIP.pdf -> Multimodal/CLIP.pdf  (0.872)
Archived PPO.pdf -> RL/PPO.pdf  (0.867)
Archived ResNet.pdf -> CV/ResNet.pdf  (0.825)
Processed: 4 | failed: 0

$ find add inbox -name '*.pdf' | sort
add/NLP/Transformer.pdf
inbox/CV/ResNet.pdf
inbox/Multimodal/CLIP.pdf
inbox/NLP/BERT.pdf
inbox/RL/PPO.pdf
```

### 中英文以文搜图

```text
$ python main.py index_images "$MM_DATA_DIR/coco128/images/train2017"
Indexed: 0 | cached: 128 | failed: 0

$ python main.py search_image '一张有长颈鹿的照片' --top-k 3
1. [0.283] /mnt/data1/lezh/multi_model/coco128/images/train2017/000000000025.jpg
2. [0.282] /mnt/data1/lezh/multi_model/coco128/images/train2017/000000000072.jpg
3. [0.276] /mnt/data1/lezh/multi_model/coco128/images/train2017/000000000581.jpg

$ python main.py search_image 'a photo of a dog' --top-k 3
1. [0.277] /mnt/data1/lezh/multi_model/coco128/images/train2017/000000000400.jpg
2. [0.270] /mnt/data1/lezh/multi_model/coco128/images/train2017/000000000490.jpg
3. [0.266] /mnt/data1/lezh/multi_model/coco128/images/train2017/000000000074.jpg
```

# MM-DataForge 🔨

> 用自动化流水线锻造高质量多模态推理数据集

![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg?style=flat-square)
![License](https://img.shields.io/badge/License-Apache%202.0-orange.svg?style=flat-square)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg?style=flat-square)

---

## 为什么要做这个

训练多模态大模型，数据是一切的基础。但现实是：

**空间推理数据集**要么规模太小，���么标注成本极高；**时序理解数据**依赖人工视频标注，几乎没有可复用的工具；**语音推理数据**更是几乎空白。

市面上现有的数据构建工具大多是单模态的，或者需要大量人工介入。MM-DataForge 尝试做一件简单的事：把数据生成、质量过滤、一致性校验这三件事合并到一个可配置的流水线里，同时覆盖图像、视频、音频三个模态。

不是什么革命性工作。就是把这几件琐碎的事做好。

## 核心功能

**三模态生成器**

| 模态 | 推理类型 | 样本形式 |
|------|---------|---------|
| 空间（图像） | 位置关系 / 计数 / MCQ | 二元判断 + 四选一 |
| 时序（视频） | 事件排序 / 时长估计 / 时间定位 | 四选一 |
| 语音（音频） | 事件检测 / 情感识别 / 音频排序 | 二元 + 四选一 |

**两级质量控制**

1. **一致性校验（本地）** — 检测重复问题、空答案、MCQ 选项和答案的对应关系
2. **LLM-as-Judge（可选）** — 调用 GPT-4o-mini / Claude 对样本的清晰度、可回答性、难度、正确性打分，低分过滤

**可配置流水线**

```yaml
# configs/default.yaml
generation:
  n_spatial: 2000
  n_temporal: 2000
  n_audio: 1000
quality:
  judge:
    enabled: true
    provider: openai
    model: gpt-4o-mini
    threshold: 0.6
```

## 快速上手

```bash
pip install -e .
```

生成一个小规模测试集：

```bash
python scripts/generate_dataset.py \
  --n-spatial 200 \
  --n-temporal 200 \
  --n-audio 100 \
  --output ./outputs/test_run
```

查看数据质量报告：

```bash
python scripts/evaluate_quality.py ./outputs/test_run
```

或者在 Python 里直接用：

```python
from mm_dataforge.generators import SpatialReasoningGenerator
from mm_dataforge.quality import ConsistencyChecker

gen = SpatialReasoningGenerator({"question_types": ["binary", "mcq"]})
source = SpatialReasoningGenerator.make_synthetic_source(n_objects=4)
sample = gen.generate_one(source)

print(sample.question)
print(sample.answer)
print(sample.choices)
```

## 接入自己的数据

生成器接受标准化的 `source` 字典作为输入，你只需要把自己的标注数据转成对应格式。

**空间推理 source 格式**

```python
source = {
    "image": PIL.Image,  # 或 None（仅用于 bbox 推理）
    "objects": [
        {"label": "red circle", "bbox": [x1, y1, x2, y2]},
        {"label": "blue square", "bbox": [x1, y1, x2, y2]},
    ]
}
```

**时序推理 source 格式**

```python
source = {
    "events": [
        {"label": "person walks in", "start": 2.3, "end": 5.1},
        {"label": "door closes",    "start": 6.0, "end": 6.8},
    ],
    "duration": 30.0,
    "fps": 30,
}
```

**音频推理 source 格式**

```python
source = {
    "events": [{"label": "dog barking", "start": 1.0, "end": 3.5, "confidence": 0.92}],
    "transcript": "optional ASR text",
    "emotion": "happy",
    "duration": 10.0,
    "sample_rate": 16000,
}
```

## LLM Judge 配置

在 `configs/default.yaml` 里开启 judge：

```yaml
quality:
  judge:
    enabled: true
    provider: openai      # 或 anthropic
    model: gpt-4o-mini
    threshold: 0.6        # 低于此分数的样本会被丢弃
```

然后设置环境变量：

```bash
export OPENAI_API_KEY=sk-...
# 或
export ANTHROPIC_API_KEY=...
```

Judge 会对每个样本打 4 维度分数（清晰度、可回答性、难度、正确性），加权合并成 `[0, 1]` 的质量分。

## 输出格式

每个样本以 JSONL 格式存储：

```json
{
  "id": "a3f2b1c0",
  "modality": "spatial",
  "question": "Is the red circle to the left of the blue square?",
  "answer": "yes",
  "choices": null,
  "metadata": {"type": "binary", "objects": ["red circle", "blue square"]},
  "quality_score": 0.82
}
```

## 测试

```bash
pytest tests/ -v
```

## 已知问题 / TODO

- [ ] 时序生成器对视频时长极短（< 5s）的 source 可能报错，需要在外部 catch
- [ ] LLM judge 的 retry 在 Anthropic API 限速时偶尔还是会失败，下一版加 exponential backoff
- [ ] 音频推理目前是基于标注的，还没有接入真实的音频特征提取（Whisper / Wav2Vec2）
- [ ] TODO: ���一个 Jupyter 演示 notebook

## 引用

如果你觉得这个工具有用：

```bibtex
@misc{mm-dataforge,
  author = {尊嘟假嘟},
  title  = {MM-DataForge: Compositional Multimodal Reasoning Dataset Builder},
  year   = {2025},
  url    = {https://github.com/zeroapplet/mm-data-forge}
}
```

## License

Apache 2.0

---

## Changelog

- **v0.2.0** (2025-03): Batch iter helper, tests package fix, README updates
- **v0.1.0** (2025-01): Initial release with spatial/temporal/audio generators + consistency checker

# Transformer 中英机器翻译

基于 Transformer 的中英双向神经机器翻译 (NMT) 系统，使用 PyTorch 实现。评估指标为 BLEU。

## 项目结构

```
hw3/
├── config.py                 # 超参数与路径配置
├── dataset.py                # 数据集加载与 DataLoader
├── model.py                  # Transformer 模型实现
├── train.py                  # 训练脚本
├── translate.py              # 翻译推理（Beam Search）
├── evaluate.py               # BLEU 评估
├── best_model.pt             # 训练后生成的最优模型权重
├── loss_curve.png            # 训练后生成的 Loss 曲线图
├── README.md
└── cmn-eng-simple/           # 数据集目录
    ├── training.txt           # 训练集 (18000 句对)
    ├── validation.txt         # 验证集 (500 句对)
    ├── testing.txt            # 测试集 (2636 句对)
    ├── word2int_en.json       # 英文词 -> 索引
    ├── word2int_cn.json       # 中文词 -> 索引
    ├── int2word_en.json       # 索引 -> 英文词
    ├── int2word_cn.json       # 索引 -> 中文词
    └── preprocess/            # 数据预处理脚本
        ├── cmn.txt            # 原始平行语料
        ├── tokenizer.py       # 分词 (jieba + nltk)
        ├── build_dictionary.sh # BPE + 词表构建
        └── build_dataset.py   # 训练/验证/测试集划分
```

## 环境配置

- Python 3.13
- PyTorch 2.9+ (CUDA 12.6)
- nltk
- matplotlib

```bash
# 创建虚拟环境并安装依赖
python -m venv .venv
.venv/Scripts/pip install torch nltk matplotlib
```

## 数据说明

数据来源：cmn-eng 平行语料，经预处理后得到中英句对。

**数据格式**：每行为一个句对，英文和中文以 Tab 分隔，各自内部以空格分词。

```
it 's none of your concern . 	这不关 你 的 事 。
she has a habit of bi@@ ting her na@@ ils . 	她 有 咬 指甲 的 习惯 。
```

**分词策略**：
- 英文：nltk word_tokenize + BPE (subword-nmt)，`@@` 为子词连接标记（如 `bi@@ ting` -> `biting`）
- 中文：jieba 分词

**数据规模**：
| 集合 | 数量 |
|------|------|
| 训练集 | 18000 |
| 验证集 | 500 |
| 测试集 | 2636 |
| 英文词表 | 3922 |
| 中文词表 | 3775 |

**特殊 Token**：
| Token | 索引 | 用途 |
|-------|------|------|
| `<PAD>` | 0 | 填充 |
| `<BOS>` | 1 | 句子起始 |
| `<EOS>` | 2 | 句子结束 |
| `<UNK>` | 3 | 未知词 |

## 模型架构

标准 Transformer 编码器-解码器结构 (Vaswani et al., 2017)。

```
Transformer(
  src_embedding:    Embedding(3922, 256, padding_idx=0)
  tgt_embedding:    Embedding(3775, 256, padding_idx=0)
  pos_encoding:     PositionalEncoding(d_model=256, max_len=100)
  encoder:          Encoder(layers=3)
  decoder:          Decoder(layers=3)
  output_proj:      Linear(256 -> 3775)
)
```

**组件说明**：

| 组件 | 描述 |
|------|------|
| `PositionalEncoding` | 正弦/余弦位置编码 |
| `MultiHeadAttention` | 多头缩放点积注意力 (4 heads, d_k=64) |
| `PositionwiseFeedForward` | 两层前馈网络 (256 -> 512 -> 256)，ReLU 激活 |
| `EncoderLayer` | 自注意力 + Add&Norm + FFN + Add&Norm |
| `DecoderLayer` | 掩码自注意力 + 交叉注意力 + FFN，各带 Add&Norm |

**模型参数量**：约 6,894,271

## 超参数配置

所有配置集中在 `config.py` 中：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `d_model` | 256 | 模型维度 |
| `n_heads` | 4 | 注意力头数 |
| `n_layers` | 3 | 编码器/解码器层数 |
| `d_ff` | 512 | 前馈网络隐藏层维度 |
| `dropout` | 0.1 | Dropout 比率 |
| `max_len` | 100 | 最大序列长度 |
| `batch_size` | 64 | 批大小 |
| `lr` | 3e-4 | 基础学习率 (Noam 缩放) |
| `epochs` | 30 | 最大训练轮数 |
| `warmup_steps` | 4000 | 学习率预热步数 |
| `label_smoothing` | 0.1 | 标签平滑系数 |
| `grad_clip` | 1.0 | 梯度裁剪范数 |
| `patience` | 5 | 早停容忍轮数 |

## 使用方法

### 1. 训练

```bash
# 默认训练 (en -> cn 方向)
python train.py
```

训练过程会输出每轮的 Train Loss、Valid Loss、学习率和耗时。最优模型自动保存到 `best_model.pt`，Loss 曲线保存到 `loss_curve.png`。

训练日志示例：
```
Device: cuda
EN vocab: 3922, CN vocab: 3775
Train samples: 18000, Valid samples: 500
Model parameters: 6,894,271
Epoch 01/30 | Train Loss: 6.1234 | Valid Loss: 5.8765 | LR: 0.000123 | Time: 12.3s
  -> Saved best model (valid loss: 5.8765)
```

### 2. 翻译

```bash
# 交互式翻译 (英 -> 中)
python translate.py --direction en2cn

# 交互式翻译 (中 -> 英)
python translate.py --direction cn2en

# 单句翻译
python translate.py --input "hello world" --direction en2cn

# 使用贪心解码 (默认 Beam Search)
python translate.py --input "hello world" --greedy

# 指定 beam size
python translate.py --input "hello world" --beam_size 10

# 指定 checkpoint 路径
python translate.py --input "hello world" --checkpoint best_model.pt
```

翻译示例：
```
EN: he is a teacher .
CN: 他 是 老师 。
```

### 3. 评估

```bash
# 评估双向 BLEU
python evaluate.py --direction both

# 仅评估 en -> cn
python evaluate.py --direction en2cn

# 仅评估 cn -> en
python evaluate.py --direction cn2en

# 使用贪心解码
python evaluate.py --direction both --greedy
```

输出示例：
```
==================================================
Evaluating en2cn
==================================================
Test samples: 2636
Model loaded.

en2cn Corpus BLEU: 18.42

Sample translations (first 5):
--------------------------------------------------------------------------------
REF: 他 是 老师 。
HYP: 他 是 一个 老师 。

REF: 这 不 关 你 的 事 。
HYP: 这 不 是 你 的 事 。
```

## 训练细节

- **优化器**：Adam (beta1=0.9, beta2=0.98, eps=1e-9)
- **学习率调度**：Noam scheduler（Transformer 原文方案），先线性预热再按步数平方根衰减
- **损失函数**：CrossEntropyLoss，忽略 PAD 位置，带 0.1 标签平滑
- **梯度裁剪**：最大范数 1.0
- **早停**：验证集 Loss 连续 5 轮不下降则停止
- **Checkpoint**：保存模型权重、超参数配置、验证 Loss 和轮次

## 数据预处理

数据预处理已完成，无需重新运行。预处理流程如下：

```bash
cd cmn-eng-simple/preprocess
bash build_dictionary.sh
```

流程：
1. `tokenizer.py`：对原始 `cmn.txt` 进行分词（英文用 nltk，中文用 jieba）
2. `subword-nmt learn-bpe`：学习英文 BPE 编码（5000 合并操作）
3. `subword-nmt apply-bpe`：将 BPE 应用于英文文本
4. `subword-nmt get-vocab`：提取英文词表
5. `build_dataset.py`：构建中英文词表，过滤低频词（出现 < 3 次），划分训练/验证/测试集

## 评估指标

使用 **BLEU** (Bilingual Evaluation Understudy) 作为翻译质量评估指标。

- 使用 `nltk.translate.bleu_score.corpus_bleu` 计算语料级 BLEU
- 使用 SmoothingFunction.method1 平滑（避免零计数导致 BLEU 为 0）
- 英文反分词：合并 `@@` BPE 标记（如 `re@@ sted` -> `rested`）
- 中文反分词：直接使用分词结果

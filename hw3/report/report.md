# Hw3：基于 Transformer 的 en2zh 实现
> 独宇涵 231880151
## 理论分析
在翻译任务中，模型的输入是英文源句子，输出是对应的中文目标句子。Transformer 将机器翻译建模为一个条件生成问题，即在给定源语言句子 $x$ 的条件下，生成目标语言句子 $y$。模型学习的是条件概率：

\[
P(y|x)=\prod_{t=1}^{T}P(y_t|y_{<t},x)
\]

其中，$x$ 表示源语言句子，$y_t$ 表示目标语言句子中的第 $t$ 个 token，$y_{<t}$ 表示当前位置之前已经生成的目标 token。模型在训练时通常使用真实目标序列的前缀作为 decoder 输入；在推理时则采用自回归生成方式，从起始符号开始逐步预测下一个 token，直到生成结束符号。

本次实验中实现的 **Transformer** 模型由编码器和解码器两部分组成，整个流程可以概括为：
\[
\text{source sentence} \rightarrow \text{encoder} \rightarrow \text{contextual representations}
\]

\[
\text{target} + \text{encoder output} \rightarrow \text{decoder} \rightarrow \text{next-token prediction}
\]
### Encoder
由三层堆叠的 Encoder-Layer 组成，每层包含：
- **multihead attention**
- **Add & LayerNorm**
- **Positionwise Feed-Forward**
- **Add & LayerNorm**
#### Multihead Attention
- 输入：查询 (Q)、键 (K)、值 (V) 三个矩阵
- 计算：将 Q、K、V 分成多个头，分别计算缩放点积注意力，然后将结果拼接并线性变换

本次实验采用的默认设置为 4 heads，每个 head 的维度为 64（总维度 256）
$$
\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h)W^O
$$
其中 $\text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$

### Decoder
由三层堆叠的 Decoder-layer 组成，每层包含：
- **masked multihead attention**
- **Add & LayerNorm**
- **Cross attention**
- **Add & LayerNorm**
- **Positionwise Feed-Forward**
- **Add & LayerNorm**

#### Masked Multihead Attention
使用 Causal Mask 来确保解码器在预测下一个 token 时只能看到当前和之前的 tokens，防止信息泄露。
$$
\text{MaskedMultiHead}(Q, K, V) = \text{MultiHead}(Q, K, V) \odot \text{Mask}
$$

#### Cross Attention
解码器的 Cross Attention 机制允许解码器在生成每个 token 时关注编码器的输出，从而利用源语言的信息来指导目标语言的生成。
$$
Q = H_{\text{decoder}}W^Q,\quad 
K = H_{\text{encoder}}W^K,\quad V = H_{\text{encoder}}W^V
$$

## 训练流程

### 损失函数
使用交叉熵损失函数，并设置 `ignore_index=0` 忽略 padding 时补充的部分，同时采用标签平滑（epsilon = 0.1），防止模型对训练数据过度自信。

$$y_{smooth} = (1 - \epsilon) \cdot y_{one-hot} + \frac{\epsilon}{K}$$

### 优化器
采用 Adam 优化器，参数设置为：
- $\beta_1 = 0.9, \beta_2 = 0.98, \epsilon = 10^{-9}$
- 初始学习率设为 0，由 Noam 调度器动态调整

### 学习率调度
使用 Noam 学习率调度器，公式为：
$$
lr = d_{model}^{-0.5} \cdot \min(step^{-0.5}, step \cdot warmup\_steps^{-1.5})
$$
其中 $d_{model}=256$，$warmup\_steps=4000$。训练初期学习率线性增长（warmup 阶段），之后按步数的平方根倒数衰减。

### 训练策略
- **批大小**：64
- **最大训练轮数**：30 epochs
- **梯度裁剪**：`max_norm=1.0`，防止梯度爆炸
- **早停**：监控验证集损失，若连续 5 个 epoch 验证损失未下降则停止训练

### 训练流程
每个 epoch 的训练步骤：
1. 对每个 batch：编码源序列和目标序列，生成对应的 mask
2. 前向传播：通过 Transformer 得到 logits
3. 计算损失：交叉熵损失（忽略 padding 位置）
4. 反向传播：计算梯度
5. 梯度裁剪：限制梯度范数不超过 1.0
6. 参数更新：Adam 优化器更新权重
7. 学习率调整：Noam 调度器更新学习率
8. 验证：在验证集上评估损失，判断是否保存模型或触发早停

![训练流程图](/results/loss_plot.png)

## 实验结果

### 评估指标：BLEU

BLEU（Bilingual Evaluation Understudy）是机器翻译中最常用的自动评估指标，通过计算模型生成的译文与参考译文之间的 n-gram 重合度来衡量翻译质量。

BLEU 的核心思想是：**生成的译文与参考译文越相似，翻译质量越高**。它统计译文中有多少 n-gram 出现在参考译文中，并对过短的译文施加惩罚（brevity penalty）。

#### BLEU-N 的计算

BLEU-N 衡量 n-gram 级别的精确率，公式为：

$$
BLEU-N = BP \cdot \exp\left(\sum_{n=1}^{N} w_n \log p_n\right)
$$

其中：
- $p_n$ 是 n-gram 精确率：译文中匹配的 n-gram 数量 / 译文中 n-gram 总数
$$p_n = \frac{\sum_{\text{n-gram} \in \text{candidate}} \text{Count}_{\text{clip}}(\text{n-gram})}{\sum_{\text{n-gram} \in \text{candidate}}\text{Count}(\text{n-gram})}$$
- $w_n$ 是权重，通常取 $\frac{1}{N}$
- $BP$ 是长度惩罚系数（Brevity Penalty）：当译文长度小于参考译文时进行惩罚

$$
BP = \begin{cases}
1 & \text{if } c > r \\
e^{1-r/c} & \text{if } c \leq r
\end{cases}
$$

其中 $c$ 是译文长度，$r$ 是参考译文长度。

#### BLEU1 - BLEU4

本实验分别计算 BLEU-1 到 BLEU-4 四个指标：

一般来说，BLEU-4 是最常用的综合指标，但 BLEU-1 到 BLEU-3 也能反映翻译在不同粒度上的质量。

## 项目结构
```
hw3/
├── config.py                 # 超参数与路径配置
├── dataset.py                # 数据集加载与 DataLoader
├── model.py                  # Transformer 模型实现
├── train.py                  # 训练脚本
├── translate.py              # 翻译推理（Beam Search）
├── evaluate.py               # BLEU 评估
└── cmn-eng-simple/           # 数据集
```
### dataset.py
训练数据处理文件，定义了两类：**Vocab** 和 **TranslationDataset**

- **Vocab**：用于管理词表，提供了 `encode` 和 `decode` 方法来进行文本与 ID 之间的转换。
- **TranslationDataset**：继承自 PyTorch 的 `Dataset`，用于加载和处理翻译数据，返回编码后的输入和目标序列。

`build_dataloaders` 创建三个 DataLoader 实例，分别用于训练、验证和测试。（每个 batch 内的序列长度通过 padding 统一）

### model.py
Transformer 模型实现文件
#### MultiHeadAttention
实现了多头注意力的计算机制
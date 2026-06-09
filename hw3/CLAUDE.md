# Chinese-English Translation with Transformer

## Project Overview

NLP homework project: Transformer-based neural machine translation (NMT) for Chinese-English bidirectional translation. Uses PyTorch. Evaluation metric: BLEU.

## Current Status

- [x] Data preprocessing (tokenization, BPE, dictionary building)
- [x] Dataset split: training (18000), validation (500), testing (2636)
- [x] Vocabulary: EN ~3922, CN ~3775. Special tokens: `<PAD>`=0, `<BOS>`=1, `<EOS>`=2, `<UNK>`=3
- [x] Dataset & DataLoader with bidirectional support (`dataset.py`)
- [x] Transformer model (`model.py`) - ~6.9M params
- [x] Training loop with Noam scheduler, early stopping, loss plotting (`train.py`)
- [x] Beam search inference with bidirectional support (`translate.py`)
- [x] BLEU evaluation for both directions (`evaluate.py`)

## Files

```
hw3/
├── config.py           # All hyperparameters and paths
├── dataset.py          # Vocab, TranslationDataset, DataLoader
├── model.py            # Transformer (PositionalEncoding, MultiHeadAttention, Encoder, Decoder)
├── train.py            # Training loop, NoamScheduler, checkpoint saving
├── translate.py        # Beam search + greedy decode, bidirectional translation
├── evaluate.py         # Corpus BLEU evaluation
└── cmn-eng-simple/     # Preprocessed data
    ├── training.txt / validation.txt / testing.txt
    ├── word2int_en.json / word2int_cn.json
    ├── int2word_en.json / int2word_cn.json
    └── preprocess/     # Raw data and preprocessing scripts
```

## Model Architecture

Small Transformer: `d_model=256, n_heads=4, n_layers=3, d_ff=512, dropout=0.1`

## Usage

```bash
# Train (en->cn direction, default)
python train.py

# Translate interactively
python translate.py --direction en2cn --beam_size 5
python translate.py --direction cn2en --beam_size 5

# Translate single sentence
python translate.py --input "hello world" --direction en2cn

# Evaluate BLEU on test set
python evaluate.py --direction both --beam_size 5
```

## Key Config (config.py)

| Param | Default | Description |
|-------|---------|-------------|
| d_model | 256 | Model dimension |
| n_heads | 4 | Attention heads |
| n_layers | 3 | Encoder/Decoder layers |
| d_ff | 512 | Feed-forward dimension |
| batch_size | 64 | Training batch size |
| lr | 3e-4 | Base learning rate (Noam scale) |
| epochs | 30 | Max training epochs |
| warmup_steps | 4000 | Noam scheduler warmup |
| label_smoothing | 0.1 | Label smoothing for CE loss |
| patience | 5 | Early stopping patience |

## Data Format

Each line: `english_sentence\tchinese_sentence` (tab-separated). English uses BPE `@@` markers. Chinese uses jieba word segmentation. Tokens are space-separated.

## Notes

- Checkpoint saves model state + config dict for easy reloading
- BPE `@@` markers are merged during detokenization for BLEU
- `<PAD>` excluded from loss via `ignore_index`
- Training uses `matplotlib` for loss curve plotting (saves to `loss_curve.png`)

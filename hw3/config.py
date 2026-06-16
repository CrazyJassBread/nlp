from dataclasses import dataclass, field
import torch


@dataclass
class Config:
    # Data paths
    data_dir: str = "cmn-eng-simple"
    train_file: str = "cmn-eng-simple/training.txt"
    valid_file: str = "cmn-eng-simple/validation.txt"
    test_file: str = "cmn-eng-simple/testing.txt"
    en_w2i_file: str = "cmn-eng-simple/word2int_en.json"
    cn_w2i_file: str = "cmn-eng-simple/word2int_cn.json"
    en_i2w_file: str = "cmn-eng-simple/int2word_en.json"
    cn_i2w_file: str = "cmn-eng-simple/int2word_cn.json"

    # Vocabulary special tokens
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2
    unk_id: int = 3 # Added unk_id for unknown tokens

    # Model architecture
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 3
    d_ff: int = 512
    dropout: float = 0.1
    max_len: int = 100

    # Training
    batch_size: int = 64
    lr: float = 3e-4
    epochs: int = 30
    warmup_steps: int = 4000
    label_smoothing: float = 0.1
    grad_clip: float = 1.0
    patience: int = 5

    # Device
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")

    # Checkpoint
    checkpoint_path: str = "results/best_model.pt"
    loss_plot_path: str = "results/loss_plot.png"
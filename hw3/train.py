import math
import time
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import Config
from dataset import build_dataloaders
from model import Transformer, make_src_mask, make_causal_mask


class NoamScheduler:
    """Warmup + inverse sqrt decay scheduler from 'Attention Is All You Need'."""
    def __init__(self, optimizer, d_model: int, warmup_steps: int):
        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self.step_num = 0

    def step(self):
        self.step_num += 1
        lr = self.d_model ** (-0.5) * min(self.step_num ** (-0.5), self.step_num * self.warmup_steps ** (-1.5))
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr
        return lr


def train_epoch(model, loader, criterion, optimizer, scheduler, device):
    model.train()
    total_loss = 0
    for src, tgt_in, tgt_out in loader:
        src, tgt_in, tgt_out = src.to(device), tgt_in.to(device), tgt_out.to(device)
        src_mask = make_src_mask(src, Config.pad_id).to(device)
        tgt_mask = make_causal_mask(tgt_in, Config.pad_id).to(device)

        logits = model(src, tgt_in, src_mask, tgt_mask)
        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), Config.grad_clip)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    for src, tgt_in, tgt_out in loader:
        src, tgt_in, tgt_out = src.to(device), tgt_in.to(device), tgt_out.to(device)
        src_mask = make_src_mask(src, Config.pad_id).to(device)
        tgt_mask = make_causal_mask(tgt_in, Config.pad_id).to(device)

        logits = model(src, tgt_in, src_mask, tgt_mask)
        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
        total_loss += loss.item()
    return total_loss / len(loader)


def plot_losses(train_losses, valid_losses, save_path=Config.loss_plot_path):
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(valid_losses, label="Valid Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training & Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()
    print(f"Loss curve saved to {save_path}")


def main():
    cfg = Config()
    print(f"Device: {cfg.device}")

    en_vocab, cn_vocab, train_loader, valid_loader, _ = build_dataloaders(cfg)
    print(f"EN vocab: {en_vocab.size}, CN vocab: {cn_vocab.size}")
    print(f"Train samples: {len(train_loader.dataset)}, Valid samples: {len(valid_loader.dataset)}")

    model = Transformer(cfg, en_vocab.size, cn_vocab.size).to(cfg.device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {total_params:,}")

    criterion = nn.CrossEntropyLoss(ignore_index=cfg.pad_id, label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0, betas=(0.9, 0.98), eps=1e-9)
    scheduler = NoamScheduler(optimizer, cfg.d_model, cfg.warmup_steps)

    best_valid_loss = float("inf")
    patience_counter = 0
    train_losses, valid_losses = [], []

    for epoch in range(1, cfg.epochs + 1):
        start = time.time()
        train_loss = train_epoch(model, train_loader, criterion, optimizer, scheduler, cfg.device)
        valid_loss = validate(model, valid_loader, criterion, cfg.device)
        elapsed = time.time() - start

        train_losses.append(train_loss)
        valid_losses.append(valid_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        print(f"Epoch {epoch:02d}/{cfg.epochs} | "
              f"Train Loss: {train_loss:.4f} | Valid Loss: {valid_loss:.4f} | "
              f"LR: {current_lr:.6f} | Time: {elapsed:.1f}s")

        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            patience_counter = 0
            torch.save({
                'model_state_dict': model.state_dict(),
                'config': {
                    'd_model': cfg.d_model,
                    'n_heads': cfg.n_heads,
                    'n_layers': cfg.n_layers,
                    'd_ff': cfg.d_ff,
                    'dropout': cfg.dropout,
                    'src_vocab_size': en_vocab.size,
                    'tgt_vocab_size': cn_vocab.size,
                },
                'valid_loss': valid_loss,
                'epoch': epoch,
            }, cfg.checkpoint_path)
            print(f"  -> Saved best model (valid loss: {valid_loss:.4f})")
        # 先去掉早停，看看训练曲线
        # else:
        #     patience_counter += 1
        #     if patience_counter >= cfg.patience:
        #         print(f"Early stopping at epoch {epoch}")
        #         break

    plot_losses(train_losses, valid_losses)
    print(f"Training complete. Best valid loss: {best_valid_loss:.4f}")


if __name__ == "__main__":
    main()

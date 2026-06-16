import json
import torch
from torch.utils.data import Dataset, DataLoader
from config import Config


class Vocab:
    def __init__(self, w2i_path: str, i2w_path: str):
        with open(w2i_path, "r", encoding="utf-8") as f:
            self.w2i = json.load(f)
        with open(i2w_path, "r", encoding="utf-8") as f:
            self.i2w = json.load(f)
        self.size = len(self.w2i)

    def encode(self, tokens: list[str]) -> list[int]:
        # 依照 w2i 的映射，将输入的 token 列表转换为对应的 ID 列表，未登录词使用 unk_id
        return [self.w2i.get(t, Config.unk_id) for t in tokens]

    def decode(self, ids: list[int]) -> list[str]:
        # 同理，依照 i2w，将输入的 ID 列表转化回对应得 Token 列表
        words = []
        for idx in ids:
            w = self.i2w.get(str(idx), "<UNK>")
            if w in ("<PAD>", "<BOS>"):
                continue
            if w == "<EOS>":
                break
            words.append(w)
        return words


class TranslationDataset(Dataset):
    def __init__(self, filepath: str, en_vocab: Vocab, cn_vocab: Vocab, max_len: int):
        self.pairs = []
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t") # 
                if len(parts) != 2:
                    continue
                en_tokens = parts[0].split()
                cn_tokens = parts[1].split()
                if len(en_tokens) > max_len - 2 or len(cn_tokens) > max_len - 2:
                    continue
                en_ids = [Config.bos_id] + en_vocab.encode(en_tokens) + [Config.eos_id]
                cn_ids = [Config.bos_id] + cn_vocab.encode(cn_tokens) + [Config.eos_id]
                self.pairs.append((en_ids, cn_ids))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        return self.pairs[idx]


def make_collate_fn(direction='en2cn'):
    """Return a collate_fn with the specified translation direction."""
    def collate_fn(batch):
        en_batch, cn_batch = zip(*batch)
        if direction == 'en2cn':
            src_batch, tgt_batch = en_batch, cn_batch
        else:
            src_batch, tgt_batch = cn_batch, en_batch

        src_max_len = max(len(x) for x in src_batch)
        tgt_max_len = max(len(x) for x in tgt_batch)

        # 使用 0 作为填充，让一个 batch 内的序列长度一致
        src_padded = [x + [Config.pad_id] * (src_max_len - len(x)) for x in src_batch]
        tgt_padded = [x + [Config.pad_id] * (tgt_max_len - len(x)) for x in tgt_batch]

        src_tensor = torch.tensor(src_padded, dtype=torch.long)
        tgt_tensor = torch.tensor(tgt_padded, dtype=torch.long)

        tgt_input = tgt_tensor[:, :-1]
        tgt_output = tgt_tensor[:, 1:]

        return src_tensor, tgt_input, tgt_output
    return collate_fn


def build_dataloaders(cfg: Config, direction='en2cn'):
    en_vocab = Vocab(cfg.en_w2i_file, cfg.en_i2w_file)
    cn_vocab = Vocab(cfg.cn_w2i_file, cfg.cn_i2w_file)

    if direction == 'en2cn':
        src_vocab, tgt_vocab = en_vocab, cn_vocab
    else:
        src_vocab, tgt_vocab = cn_vocab, en_vocab

    train_ds = TranslationDataset(cfg.train_file, en_vocab, cn_vocab, cfg.max_len)
    valid_ds = TranslationDataset(cfg.valid_file, en_vocab, cn_vocab, cfg.max_len)
    test_ds = TranslationDataset(cfg.test_file, en_vocab, cn_vocab, cfg.max_len)

    collate = make_collate_fn(direction)
    train_loader = DataLoader(train_ds, cfg.batch_size, shuffle=True, collate_fn=collate)
    valid_loader = DataLoader(valid_ds, cfg.batch_size, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(test_ds, cfg.batch_size, shuffle=False, collate_fn=collate)

    return src_vocab, tgt_vocab, train_loader, valid_loader, test_loader

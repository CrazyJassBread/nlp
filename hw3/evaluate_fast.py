import argparse
import re
import torch
from tqdm import tqdm
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from config import Config
from dataset import build_dataloaders
from model import Transformer, make_src_mask


def detokenize_en(tokens):
    """Merge BPE markers and join tokens."""
    text = " ".join(tokens)
    text = re.sub(r'@@ ?', '', text)
    return text.split()


def detokenize_cn(tokens):
    """Chinese tokens are already segmented, just return as list."""
    return tokens


@torch.no_grad()
def evaluate_bleu_batch_greedy(model, loader, src_vocab, tgt_vocab, cfg, direction='en2cn', max_len=50):
    """Compute corpus-level BLEU score with batched greedy decoding."""
    model.eval()
    references = []
    hypotheses = []

    detokenize_tgt = detokenize_cn if direction == 'en2cn' else detokenize_en

    for src, tgt_in, tgt_out in tqdm(loader, desc=f"Evaluating {direction}", unit="batch"):
        src = src.to(cfg.device)
        src_mask = make_src_mask(src, cfg.pad_id).to(cfg.device)
        batch_size = src.size(0)

        # Encode entire batch at once
        enc_out = model.encode(src, src_mask)

        # Autoregressive decode entire batch
        ys = torch.full((batch_size, 1), cfg.bos_id, dtype=torch.long, device=cfg.device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=cfg.device)

        for _ in range(max_len):
            tgt_mask = torch.tril(torch.ones(ys.size(1), ys.size(1), device=cfg.device)).unsqueeze(0).unsqueeze(0)
            dec_out = model.decode(ys, enc_out, src_mask, tgt_mask)
            logits = model.output_proj(dec_out[:, -1, :])
            next_token = logits.argmax(dim=-1, keepdim=True)

            # Mark finished sequences
            finished |= (next_token.squeeze(-1) == cfg.eos_id)
            next_token[finished] = cfg.eos_id
            ys = torch.cat([ys, next_token], dim=1)

            if finished.all():
                break

        # Process results for each sample in batch
        for i in range(batch_size):
            # Reference
            ref_ids = tgt_out[i].tolist()
            ref_tokens = tgt_vocab.decode(ref_ids)
            ref_tokens = detokenize_tgt(ref_tokens)

            # Hypothesis - remove BOS and stop at EOS
            hyp_ids = ys[i].tolist()
            if cfg.eos_id in hyp_ids:
                hyp_ids = hyp_ids[1:hyp_ids.index(cfg.eos_id)]
            else:
                hyp_ids = hyp_ids[1:]

            hyp_tokens = tgt_vocab.decode(hyp_ids)
            hyp_tokens = detokenize_tgt(hyp_tokens)

            if not hyp_tokens:
                hyp_tokens = ['<UNK>']

            references.append([ref_tokens])
            hypotheses.append(hyp_tokens)

    smoothie = SmoothingFunction().method1
    bleu1 = corpus_bleu(references, hypotheses, weights=(1, 0, 0, 0), smoothing_function=smoothie)
    bleu2 = corpus_bleu(references, hypotheses, weights=(0.5, 0.5, 0, 0), smoothing_function=smoothie)
    bleu3 = corpus_bleu(references, hypotheses, weights=(0.333, 0.333, 0.333, 0), smoothing_function=smoothie)
    bleu4 = corpus_bleu(references, hypotheses, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothie)
    return bleu1, bleu2, bleu3, bleu4, references, hypotheses


def main():
    parser = argparse.ArgumentParser(description='Fast BLEU evaluation with batched greedy decoding')
    parser.add_argument('--direction', type=str, default='both', choices=['en2cn', 'cn2en', 'both'])
    parser.add_argument('--checkpoint', type=str, default=None)
    args = parser.parse_args()

    cfg = Config()
    directions = ['en2cn', 'cn2en'] if args.direction == 'both' else [args.direction]

    for direction in directions:
        print(f"\n{'='*50}")
        print(f"Evaluating {direction}")
        print(f"{'='*50}")

        src_vocab, tgt_vocab, _, _, test_loader = build_dataloaders(cfg, direction)
        print(f"Test samples: {len(test_loader.dataset)}")

        model = Transformer(cfg, src_vocab.size, tgt_vocab.size).to(cfg.device)
        ckpt = args.checkpoint or cfg.checkpoint_path
        checkpoint = torch.load(ckpt, map_location=cfg.device, weights_only=True)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print("Model loaded.")

        bleu1, bleu2, bleu3, bleu4, references, hypotheses = evaluate_bleu_batch_greedy(
            model, test_loader, src_vocab, tgt_vocab, cfg, direction=direction
        )

        print(f"\n{direction} Corpus BLEU Scores:")
        print(f"  BLEU-1: {bleu1*100:.2f}")
        print(f"  BLEU-2: {bleu2*100:.2f}")
        print(f"  BLEU-3: {bleu3*100:.2f}")
        print(f"  BLEU-4: {bleu4*100:.2f}")

        print(f"\nSample translations (first 5):")
        print("-" * 80)
        for i in range(min(5, len(references))):
            ref = " ".join(references[i][0])
            hyp = " ".join(hypotheses[i])
            print(f"REF: {ref}")
            print(f"HYP: {hyp}")
            print()


if __name__ == '__main__':
    main()

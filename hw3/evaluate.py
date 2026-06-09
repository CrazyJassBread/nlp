import argparse
import re
import torch
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from config import Config
from dataset import build_dataloaders
from model import Transformer, make_src_mask
from translate import beam_search


def detokenize_en(tokens):
    """Merge BPE markers and join tokens."""
    text = " ".join(tokens)
    text = re.sub(r'@@ ?', '', text)
    return text.split()


def detokenize_cn(tokens):
    """Chinese tokens are already segmented, just return as list."""
    return tokens


@torch.no_grad()
def evaluate_bleu(model, loader, src_vocab, tgt_vocab, cfg, direction='en2cn',
                  beam_size=5, use_beam=True, max_len=50):
    """Compute corpus-level BLEU score."""
    model.eval()
    references = []
    hypotheses = []

    detokenize_tgt = detokenize_cn if direction == 'en2cn' else detokenize_en

    for src, tgt_in, tgt_out in loader:
        src_mask = make_src_mask(src, cfg.pad_id)

        for i in range(src.size(0)):
            src_single = src[i:i+1]
            src_mask_single = src_mask[i:i+1]

            if use_beam:
                output_ids = beam_search(
                    model, src_single, src_mask_single, tgt_vocab.size,
                    beam_size=beam_size, max_len=max_len,
                    bos_id=cfg.bos_id, eos_id=cfg.eos_id, device=cfg.device
                )
            else:
                enc_out = model.encode(src_single.to(cfg.device), src_mask_single.to(cfg.device))
                ys = torch.tensor([[cfg.bos_id]], dtype=torch.long, device=cfg.device)
                for _ in range(max_len):
                    tgt_mask = torch.tril(torch.ones(ys.size(1), ys.size(1), device=cfg.device)).unsqueeze(0).unsqueeze(0)
                    dec_out = model.decode(ys, enc_out, src_mask_single.to(cfg.device), tgt_mask)
                    logits = model.output_proj(dec_out[:, -1, :])
                    next_token = logits.argmax(dim=-1, keepdim=True)
                    ys = torch.cat([ys, next_token], dim=1)
                    if next_token.item() == cfg.eos_id:
                        break
                output_ids = ys[0].tolist()

            # Reference
            ref_ids = tgt_out[i].tolist()
            ref_tokens = tgt_vocab.decode(ref_ids)
            ref_tokens = detokenize_tgt(ref_tokens)

            # Hypothesis
            hyp_tokens = tgt_vocab.decode(output_ids)
            hyp_tokens = detokenize_tgt(hyp_tokens)

            if not hyp_tokens:
                hyp_tokens = ['<UNK>']

            references.append([ref_tokens])
            hypotheses.append(hyp_tokens)

    smoothie = SmoothingFunction().method1
    bleu = corpus_bleu(references, hypotheses, smoothing_function=smoothie)
    return bleu, references, hypotheses


def main():
    parser = argparse.ArgumentParser(description='Evaluate Transformer with BLEU')
    parser.add_argument('--direction', type=str, default='both', choices=['en2cn', 'cn2en', 'both'])
    parser.add_argument('--beam_size', type=int, default=5)
    parser.add_argument('--greedy', action='store_true')
    parser.add_argument('--checkpoint', type=str, default=None)
    args = parser.parse_args()

    cfg = Config()
    directions = ['en2cn', 'cn2en'] if args.direction == 'both' else [args.direction]
    use_beam = not args.greedy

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

        bleu, references, hypotheses = evaluate_bleu(
            model, test_loader, src_vocab, tgt_vocab, cfg,
            direction=direction, beam_size=args.beam_size, use_beam=use_beam
        )

        print(f"\n{direction} Corpus BLEU: {bleu*100:.2f}")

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

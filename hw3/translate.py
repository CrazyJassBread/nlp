import argparse
import torch
import torch.nn.functional as F
from config import Config
from dataset import Vocab
from model import Transformer, make_src_mask


def beam_search(model, src, src_mask, tgt_vocab_size, beam_size=5, max_len=50,
                bos_id=1, eos_id=2, device='cpu', length_penalty=0.6):
    """Beam search decoding for a single source sequence."""
    model.eval()
    with torch.no_grad():
        src = src.to(device)
        src_mask = src_mask.to(device)
        enc_out = model.encode(src, src_mask)
        # Expand encoder output for beam: (beam_size, src_len, d_model)
        enc_out = enc_out.repeat(beam_size, 1, 1)
        src_mask = src_mask.repeat(beam_size, 1, 1, 1)

        # Each beam: (score, token_ids)
        beams = [(0.0, [bos_id])]
        completed = []

        for _ in range(max_len):
            all_candidates = []
            for score, tokens in beams:
                if tokens[-1] == eos_id:
                    completed.append((score, tokens))
                    continue

                tgt = torch.tensor([tokens], dtype=torch.long, device=device)
                tgt_mask = torch.tril(torch.ones(tgt.size(1), tgt.size(1), device=device)).unsqueeze(0).unsqueeze(0)
                dec_out = model.decode(tgt, enc_out[:1], src_mask[:1], tgt_mask)
                logits = model.output_proj(dec_out[:, -1, :])
                log_probs = F.log_softmax(logits, dim=-1).squeeze(0)

                topk_scores, topk_ids = log_probs.topk(beam_size)
                for i in range(beam_size):
                    new_score = score + topk_scores[i].item()
                    new_tokens = tokens + [topk_ids[i].item()]
                    all_candidates.append((new_score, new_tokens))

            if not all_candidates:
                break

            # Select top-beam_size candidates
            all_candidates.sort(key=lambda x: x[0], reverse=True)
            beams = all_candidates[:beam_size]

        # Add remaining beams to completed
        for score, tokens in beams:
            completed.append((score, tokens))

        # Apply length penalty and select best
        if not completed:
            return [bos_id]

        best = max(completed, key=lambda x: x[0] / (len(x[1]) ** length_penalty))
        return best[1]


def translate_sentence(model, sentence, src_vocab, tgt_vocab, cfg, direction='en2cn',
                       beam_size=5, use_beam=True):
    """Translate a single sentence."""
    model.eval()
    tokens = sentence.strip().split()
    src_ids = [cfg.bos_id] + src_vocab.encode(tokens) + [cfg.eos_id]
    src = torch.tensor([src_ids], dtype=torch.long)
    src_mask = make_src_mask(src, cfg.pad_id)

    if use_beam:
        output_ids = beam_search(
            model, src, src_mask, tgt_vocab.size,
            beam_size=beam_size, max_len=cfg.max_len,
            bos_id=cfg.bos_id, eos_id=cfg.eos_id, device=cfg.device
        )
    else:
        # Greedy decode
        with torch.no_grad():
            enc_out = model.encode(src.to(cfg.device), src_mask.to(cfg.device))
            ys = torch.tensor([[cfg.bos_id]], dtype=torch.long, device=cfg.device)
            for _ in range(cfg.max_len):
                tgt_mask = torch.tril(torch.ones(ys.size(1), ys.size(1), device=cfg.device)).unsqueeze(0).unsqueeze(0)
                dec_out = model.decode(ys, enc_out, src_mask.to(cfg.device), tgt_mask)
                logits = model.output_proj(dec_out[:, -1, :])
                next_token = logits.argmax(dim=-1, keepdim=True)
                ys = torch.cat([ys, next_token], dim=1)
                if next_token.item() == cfg.eos_id:
                    break
            output_ids = ys[0].tolist()

    return " ".join(tgt_vocab.decode(output_ids))


def load_model(cfg, src_vocab_size, tgt_vocab_size, checkpoint_path=None):
    """Load model from checkpoint."""
    ckpt = checkpoint_path or cfg.checkpoint_path
    checkpoint = torch.load(ckpt, map_location=cfg.device, weights_only=True)

    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint

    model = Transformer(cfg, src_vocab_size, tgt_vocab_size).to(cfg.device)
    model.load_state_dict(state_dict)
    return model


def main():
    parser = argparse.ArgumentParser(description='Translate using Transformer')
    parser.add_argument('--input', type=str, help='Input sentence (or interactive if omitted)')
    parser.add_argument('--direction', type=str, default='en2cn', choices=['en2cn', 'cn2en'])
    parser.add_argument('--beam_size', type=int, default=5)
    parser.add_argument('--greedy', action='store_true', help='Use greedy decoding instead of beam search')
    parser.add_argument('--checkpoint', type=str, default=None)
    args = parser.parse_args()

    cfg = Config()
    en_vocab = Vocab(cfg.en_w2i_file, cfg.en_i2w_file)
    cn_vocab = Vocab(cfg.cn_w2i_file, cfg.cn_i2w_file)

    if args.direction == 'en2cn':
        src_vocab, tgt_vocab = en_vocab, cn_vocab
    else:
        src_vocab, tgt_vocab = cn_vocab, en_vocab

    model = load_model(cfg, src_vocab.size, tgt_vocab.size, args.checkpoint)
    print(f"Model loaded. Direction: {args.direction}, Beam size: {args.beam_size}")

    use_beam = not args.greedy

    if args.input:
        result = translate_sentence(model, args.input, src_vocab, tgt_vocab, cfg,
                                    args.direction, args.beam_size, use_beam)
        print(f"{'CN' if args.direction == 'en2cn' else 'EN'}: {result}")
    else:
        src_label = 'EN' if args.direction == 'en2cn' else 'CN'
        tgt_label = 'CN' if args.direction == 'en2cn' else 'EN'
        print(f"Enter {src_label} sentences to translate (type 'q' to quit).\n")
        while True:
            sentence = input(f"{src_label}: ").strip()
            if sentence.lower() == 'q':
                break
            if not sentence:
                continue
            result = translate_sentence(model, sentence, src_vocab, tgt_vocab, cfg,
                                        args.direction, args.beam_size, use_beam)
            print(f"{tgt_label}: {result}\n")


if __name__ == '__main__':
    main()

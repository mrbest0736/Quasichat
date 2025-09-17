import argparse
import torch
from pytorch_model import TransformerLM, sample_sequence, load_checkpoint
from tokenizer_hf import HFTokenizerWrapper


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=False)
    parser.add_argument("--prompt", type=str, default="Hello")
    parser.add_argument("--max-new-tokens", type=int, default=20)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=0.0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # tokenizer
    tok = HFTokenizerWrapper(vocab_size=5000)
    # if checkpoint provided, try to load tokenizer from it (saved as object)
    if args.checkpoint:
        try:
            ckpt = torch.load(args.checkpoint, map_location=device)
            if "tokenizer" in ckpt:
                tok = ckpt["tokenizer"]
        except Exception:
            pass

    # model
    model = TransformerLM(
        vocab_size=tok.vocab_size if hasattr(tok, "vocab_size") else 5000
    )
    model = model.to(device)
    if args.checkpoint:
        try:
            load_checkpoint(model, None, args.checkpoint, map_location=device)
        except Exception:
            pass

    encoded = tok.encode(args.prompt)
    input_ids = torch.tensor(
        [encoded], dtype=torch.long, device=device
    )
    out = sample_sequence(
        model,
        input_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        device=device,
    )
    for seq in out:
        print(tok.decode(seq.cpu().tolist()))


if __name__ == "__main__":
    main()

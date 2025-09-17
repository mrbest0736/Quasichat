import os
import argparse
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from typing import Optional

from pytorch_model import TransformerLM, save_checkpoint
from tokenizer_hf import HFTokenizerWrapper


def train_one_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    batch: torch.Tensor,
    device: torch.device,
    clip_norm: float = 1.0,
    scaler: Optional[object] = None,
):
    """Run a single training step (for tests and smoke runs).

    Args:
        model: the model
        optimizer: optimizer
        batch: (batch, seq) LongTensor on CPU
        device: torch device
        clip_norm: gradient clipping norm
        scaler: optional amp GradScaler

    Returns: loss (float)
    """
    model.train()
    batch = batch.to(device)
    inputs = batch[:, :-1]
    labels = batch[:, 1:]
    attention_mask = inputs != 0

    logits = model(inputs, attention_mask=attention_mask)
    logits = logits.view(-1, logits.size(-1))
    labels = labels.contiguous().view(-1)

    loss = F.cross_entropy(logits, labels, ignore_index=0)

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
    optimizer.step()
    return float(loss.item())


def smoke_train(
    steps: int = 2,
    use_amp: bool = False,
    save_path: str = None,
    resume_path: str = None,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    texts = [
        "Machine learning is a subset of artificial intelligence.",
        (
            "Natural language processing enables computers to understand "
            "human language."
        ),
    ]

    tok = HFTokenizerWrapper(vocab_size=5000)
    tok.build_from_texts(texts)

    # tiny dataset
    ids = [tok.encode(t) for t in texts]
    max_len = max(len(x) for x in ids)
    padded = [x + [0] * (max_len - len(x)) for x in ids]
    batch = torch.tensor(padded, dtype=torch.long)

    model = TransformerLM(
        vocab_size=tok.vocab_size if hasattr(tok, "vocab_size") else 5000,
        d_model=128,
        n_heads=4,
        n_layers=2,
        dim_ff=512,
        max_seq_len=128,
    )
    model = model.to(device)

    optimizer = AdamW(model.parameters(), lr=5e-4)

    # optionally resume from checkpoint
    start_epoch = None
    if resume_path is not None:
        try:
            ckpt = torch.load(resume_path, map_location=device)
            model.load_state_dict(ckpt.get("model_state_dict", {}))
            opt_state = ckpt.get("optimizer_state_dict")
            if opt_state is not None:
                optimizer.load_state_dict(opt_state)
            start_epoch = ckpt.get("epoch")
            print(
                "Resumed from checkpoint:",
                resume_path,
                f"(epoch={start_epoch})",
            )
        except Exception as e:
            print("Warning: failed to resume from checkpoint:", e)

    # simple linear warmup + decay scheduler
    def get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps, num_training_steps
    ):
        def lr_lambda(current_step: int):
            if current_step < num_warmup_steps:
                return float(current_step) / float(max(1, num_warmup_steps))
            return max(
                0.0,
                float(num_training_steps - current_step)
                / float(max(1, num_training_steps - num_warmup_steps)),
            )

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    total_steps = max(1, steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=1, num_training_steps=total_steps
    )

    # optional AMP
    scaler = (
        torch.cuda.amp.GradScaler() if (
            use_amp and device.type == "cuda"
        ) else None
    )

    for step in range(steps):
        loss = train_one_step(
            model, optimizer, batch, device, clip_norm=1.0, scaler=scaler
        )
        scheduler.step()
    lr_now = scheduler.get_last_lr()[0]
    print(f"smoke step={step} loss={loss:.4f} lr={lr_now:.6f}")

    # save checkpoint
    ckpt = save_path or os.path.join(os.getcwd(), "smoke_loop_ckpt.pt")
    save_checkpoint(model, optimizer, ckpt, tokenizer=tok, epoch=0)
    print("Saved checkpoint:", ckpt)
    return ckpt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--use-amp", action="store_true")
    parser.add_argument(
        "--save-path", type=str, default=None, help="Path to save checkpoint"
    )
    parser.add_argument(
        "--resume", type=str, default=None, help="Path to resume checkpoint"
    )
    args = parser.parse_args()
    smoke_train(
        steps=args.steps,
        use_amp=args.use_amp,
        save_path=args.save_path,
        resume_path=args.resume,
    )


if __name__ == "__main__":
    main()

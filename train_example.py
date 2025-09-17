import os
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from pytorch_model import TransformerLM, save_checkpoint
from tokenizer_hf import HFTokenizerWrapper


class TextDataset(Dataset):
    def __init__(self, texts, tokenizer, max_length=64):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        ids = self.tokenizer.encode(text)
        if len(ids) > self.max_length:
            ids = ids[: self.max_length]
        return torch.tensor(ids, dtype=torch.long)


def collate_fn(batch):
    # pad to max length in batch
    max_len = max([b.size(0) for b in batch])
    padded = torch.full((len(batch), max_len), fill_value=0, dtype=torch.long)
    for i, b in enumerate(batch):
        padded[i, : b.size(0)] = b
    return padded


def train_smoke():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    texts = [
        "Machine learning is a subset of artificial intelligence.",
        (
            "Natural language processing enables computers to understand "
            "human language."
        ),
        "Deep learning uses neural networks to model complex patterns.",
    ]

    tok = HFTokenizerWrapper(vocab_size=5000)
    tok.build_from_texts(texts)

    dataset = TextDataset(texts, tok, max_length=64)
    dl = DataLoader(dataset, batch_size=2, shuffle=True, collate_fn=collate_fn)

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
    # no amp scaler used in this simple smoke example

    model.train()
    for epoch in range(1):
        for step, batch in enumerate(dl):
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            print(f"step={step} loss={loss.item():.4f}")

            # small smoke: save a checkpoint
            if step == 0:
                ckpt_path = os.path.join(os.getcwd(), "smoke_ckpt.pt")
                save_checkpoint(
                    model, optimizer, ckpt_path, tokenizer=tok, epoch=0
                )
                print("Saved checkpoint", ckpt_path)
                # generate sample
                model.eval()
                prompt = "Machine learning is"
                ids = tok.encode(prompt)
                input_ids = torch.tensor(
                    [ids], dtype=torch.long, device=device
                )
                out = model(input_ids)
                next_logits = out[0, -1, :]
                next_id = int(torch.argmax(next_logits).item())
                print("Greedy next id:", next_id)
                return


if __name__ == "__main__":
    train_smoke()

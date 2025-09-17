import torch
from train_loop import train_one_step
from pytorch_model import TransformerLM


def test_train_one_step_runs():
    # tiny batch
    batch = torch.randint(0, 100, (2, 8), dtype=torch.long)
    model = TransformerLM(
        vocab_size=200,
        d_model=32,
        n_heads=4,
        n_layers=1,
        dim_ff=128,
        max_seq_len=16,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss = train_one_step(model, optimizer, batch, device=torch.device("cpu"))
    assert isinstance(loss, float)


if __name__ == "__main__":
    test_train_one_step_runs()
    print("train step test passed")

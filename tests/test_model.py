import torch
from pytorch_model import TransformerLM


def test_forward_small():
    model = TransformerLM(
        vocab_size=1000,
        d_model=64,
        n_heads=4,
        n_layers=1,
        dim_ff=256,
        max_seq_len=32,
    )
    batch = torch.randint(0, 1000, (2, 16), dtype=torch.long)
    logits = model(batch)
    assert logits.shape == (2, 16, 1000)


if __name__ == "__main__":
    test_forward_small()
    print("test passed")

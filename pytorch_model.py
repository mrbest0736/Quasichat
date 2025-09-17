import torch
import torch.nn as nn
import torch.nn.functional as F


class TransformerLM(nn.Module):
    """A lightweight GPT-style Transformer language model using PyTorch.

    - Supports CPU and GPU.
    - Uses nn.TransformerEncoder with a causal mask for autoregressive LM.
    """

    def __init__(
        self,
        vocab_size,
        d_model=256,
        n_heads=8,
        n_layers=4,
        dim_ff=1024,
        max_seq_len=512,
        dropout=0.1,
        pad_token_id=0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.pad_token_id = pad_token_id

        self.token_emb = nn.Embedding(
            vocab_size, d_model, padding_idx=pad_token_id
        )
        self.pos_emb = nn.Embedding(max_seq_len, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model,
            n_heads,
            dim_ff,
            dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=n_layers
        )

        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=True)

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        if self.head.bias is not None:
            nn.init.zeros_(self.head.bias)

    def _build_causal_mask(self, seq_len, device):
        # mask should be True where positions are not allowed to attend
        # torch.nn.TransformerEncoder with batch_first expects
        # mask with shape (seq, seq) or (tgt_len, src_len)
        mask = torch.triu(
            torch.ones((seq_len, seq_len), device=device, dtype=torch.bool),
            diagonal=1,
        )
        return mask

    def forward(self, input_ids, attention_mask=None):
        """Forward pass.

        Args:
            input_ids: (batch, seq) LongTensor
            attention_mask: (batch, seq) BoolTensor where True indicates
            tokens to keep (not padding). Optional.

        Returns:
            logits: (batch, seq, vocab)
        """
        device = input_ids.device
        bsz, seq_len = input_ids.size()
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"seq_len ({seq_len}) > max_seq_len ({self.max_seq_len})"
            )

        positions = torch.arange(seq_len, device=device)
        positions = positions.unsqueeze(0).expand(bsz, -1)
        x = self.token_emb(input_ids) + self.pos_emb(positions)

        # build masks
        causal_mask = self._build_causal_mask(seq_len, device)

        # src_key_padding_mask expects True at positions that should be
        # masked (i.e., padding)
        src_key_padding_mask = None
        if attention_mask is not None:
            src_key_padding_mask = ~attention_mask.bool()

        out = self.encoder(
            x, mask=causal_mask, src_key_padding_mask=src_key_padding_mask
        )
        out = self.ln_f(out)
        logits = self.head(out)
        return logits


def top_k_logits(logits, k):
    """Mask logits such that only top-k remain (others set to -inf)."""
    if k <= 0:
        return logits
    v, _ = torch.topk(logits, k)
    min_topk = v[..., -1, None]
    return torch.where(
        logits < min_topk, torch.full_like(logits, float("-inf")), logits
    )


def sample_logits(logits, temperature=1.0, top_k=0):
    """Sample from logits with temperature and top-k filtering.

    logits: (vocab,)
    returns token_id (int)
    """
    if temperature <= 0:
        # greedy
        return int(torch.argmax(logits).item())
    logits = logits / temperature
    if top_k > 0:
        logits = top_k_logits(logits, k=top_k)
    probs = F.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())


def top_p_filtering(logits, top_p=0.0):
    """Filter a distribution of logits using nucleus (top-p) filtering

    Args:
        logits: 1D tensor of logits
        top_p: float in [0,1]. If 0.0, no filtering.
    Returns filtered logits where items outside nucleus are set to -inf.
    """
    if top_p <= 0.0 or top_p >= 1.0:
        return logits
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

    # Remove tokens with cumulative probability above the threshold
    sorted_indices_to_remove = cumulative_probs > top_p
    # shift the mask right to keep at least one token
    sorted_indices_to_remove[..., 1:] = (
        sorted_indices_to_remove[..., :-1].clone()
    )
    sorted_indices_to_remove[..., 0] = False

    indices_to_remove = sorted_indices[sorted_indices_to_remove]
    logits[indices_to_remove] = float("-inf")
    return logits


def sample_sequence(
    model,
    input_ids,
    max_new_tokens=20,
    temperature=1.0,
    top_k=0,
    top_p=0.0,
    device=None,
):
    """Generate sequences autoregressively for a batch.

    Args:
        model: TransformerLM instance
        input_ids: (batch, seq) LongTensor
        max_new_tokens: number of tokens to generate
        temperature: sampling temperature
        top_k: top-k sampling (0 disables)
        top_p: nucleus sampling (0 disables)
    Returns:
        generated: (batch, seq+max_new_tokens) LongTensor
    """
    model.eval()
    if device is None:
        device = next(model.parameters()).device

    bsz = input_ids.size(0)
    generated = input_ids.clone().to(device)

    with torch.no_grad():
        for _ in range(max_new_tokens):
            seq_len = generated.size(1)
            if seq_len > model.max_seq_len:
                raise ValueError("sequence length exceeds model max_seq_len")

            attention_mask = generated != model.pad_token_id
            logits = model(generated, attention_mask=attention_mask)
            next_logits = logits[:, -1, :]

            next_tokens = []
            for i in range(bsz):
                logits_i = next_logits[i]
                # apply top-p then top-k then temperature sampling
                if top_p > 0.0:
                    logits_i = top_p_filtering(logits_i.clone(), top_p=top_p)
                if top_k > 0:
                    logits_i = top_k_logits(logits_i, k=top_k)
                token = sample_logits(
                    logits_i, temperature=temperature, top_k=0
                )
                next_tokens.append(token)

            next_tokens = torch.tensor(
                next_tokens, device=device, dtype=torch.long
            ).unsqueeze(1)
            generated = torch.cat([generated, next_tokens], dim=1)

    return generated


def save_checkpoint(model, optimizer, filepath, tokenizer=None, epoch=None):
    state = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": (
            optimizer.state_dict() if optimizer is not None else None
        ),
        "epoch": epoch,
    }
    if tokenizer is not None:
        state["tokenizer"] = tokenizer
    torch.save(state, filepath)


def load_checkpoint(model, optimizer, filepath, map_location=None):
    state = torch.load(filepath, map_location=map_location)
    model.load_state_dict(state["model_state_dict"])
    if optimizer is not None and state.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(state["optimizer_state_dict"])
    return state.get("epoch")

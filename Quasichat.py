import math
import random
from collections import Counter
import pickle

# Prefer to use the faster PyTorch model and tokenizer for the demo when
# available. We'll import them lazily to avoid hard dependency for the
# pure-Python implementation.
try:
    from pytorch_model import TransformerLM, sample_sequence
    from tokenizer_hf import HFTokenizerWrapper

    _TORCH_AVAILABLE = True
except Exception:
    _TORCH_AVAILABLE = False


class AdvancedTransformerLLM:
    def __init__(
        self,
        vocab_size=50000,
        d_model=512,
        n_heads=8,
        n_layers=6,
        max_seq_len=1024,
        dropout=0.1,
    ):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.max_seq_len = max_seq_len
        self.dropout = dropout
        self.head_dim = d_model // n_heads

        # Initialize tokenizer
        self.tokenizer = AdvancedTokenizer()

        # Initialize model parameters
        self._init_parameters()

        # Training state
        self.training = True

    def _init_parameters(self):
        """Initialize all model parameters with Xavier/He initialization"""
        # Token embeddings
        self.token_embeddings = self._xavier_init(
            (self.vocab_size, self.d_model)
        )

        # Positional embeddings
        self.pos_embeddings = self._create_positional_encoding()

        # Layer normalization parameters
        self.ln_weights = []
        self.ln_biases = []

        # Multi-head attention parameters
        self.attention_layers = []

        # Feed-forward network parameters
        self.ffn_layers = []

        # Initialize transformer layers
        for _ in range(self.n_layers):
            # Attention layer parameters
            attention_params = {
                "q_weight": self._xavier_init((self.d_model, self.d_model)),
                "k_weight": self._xavier_init((self.d_model, self.d_model)),
                "v_weight": self._xavier_init((self.d_model, self.d_model)),
                "o_weight": self._xavier_init((self.d_model, self.d_model)),
                "q_bias": [0.0] * self.d_model,
                "k_bias": [0.0] * self.d_model,
                "v_bias": [0.0] * self.d_model,
                "o_bias": [0.0] * self.d_model,
            }
            self.attention_layers.append(attention_params)

            # FFN layer parameters
            ffn_params = {
                "w1": self._xavier_init((self.d_model, 4 * self.d_model)),
                "b1": [0.0] * (4 * self.d_model),
                "w2": self._xavier_init((4 * self.d_model, self.d_model)),
                "b2": [0.0] * self.d_model,
            }
            self.ffn_layers.append(ffn_params)

            # Layer normalization parameters
            self.ln_weights.append([1.0] * self.d_model)
            self.ln_biases.append([0.0] * self.d_model)

        # Output layer
        self.output_weight = self._xavier_init((self.d_model, self.vocab_size))
        self.output_bias = [0.0] * self.vocab_size

        # Final layer norm
        self.final_ln_weight = [1.0] * self.d_model
        self.final_ln_bias = [0.0] * self.d_model

    def _xavier_init(self, shape):
        """Xavier initialization for weights"""
        fan_in, fan_out = shape
        limit = math.sqrt(6.0 / (fan_in + fan_out))
        return [
            [
                random.uniform(-limit, limit)
                for _ in range(fan_out)
            ]
            for _ in range(fan_in)
        ]

    def _create_positional_encoding(self):
        """Create sinusoidal positional encodings"""
        pe = []
        for pos in range(self.max_seq_len):
            pos_enc = []
            for i in range(self.d_model):
                if i % 2 == 0:
                    pos_enc.append(
                        math.sin(pos / (10000 ** (i / self.d_model)))
                    )
                else:
                    pos_enc.append(
                        math.cos(
                            pos / (10000 ** ((i - 1) / self.d_model))
                        )
                    )
            pe.append(pos_enc)
        return pe

    def _matrix_multiply(self, A, B):
        """Matrix multiplication"""
        rows_A, cols_A = len(A), len(A[0])
        rows_B, cols_B = len(B), len(B[0])

        if cols_A != rows_B:
            raise ValueError(f"Cannot multiply matrices: {cols_A} != {rows_B}")

        result = [[0 for _ in range(cols_B)] for _ in range(rows_A)]

        for i in range(rows_A):
            for j in range(cols_B):
                for k in range(cols_A):
                    result[i][j] += A[i][k] * B[k][j]

        return result

    def _vector_add(self, a, b):
        """Element-wise vector addition"""
        return [a[i] + b[i] for i in range(len(a))]

    def _vector_subtract(self, a, b):
        """Element-wise vector subtraction"""
        return [a[i] - b[i] for i in range(len(a))]

    def _vector_multiply(self, a, b):
        """Element-wise vector multiplication"""
        return [a[i] * b[i] for i in range(len(a))]

    def _softmax(self, x):
        """Softmax activation function"""
        max_x = max(x)
        exp_x = [math.exp(val - max_x) for val in x]
        sum_exp = sum(exp_x)
        return [val / sum_exp for val in exp_x]

    def _gelu(self, x):
        """GELU activation function"""
        return (
            0.5
            * x
            * (
                1
                + math.tanh(
                    math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)
                )
            )
        )

    def _layer_norm(self, x, weight, bias, eps=1e-5):
        """Layer normalization"""
        mean = sum(x) / len(x)
        variance = sum((val - mean) ** 2 for val in x) / len(x)
        std = math.sqrt(variance + eps)

        normalized = [(val - mean) / std for val in x]
        return [
            normalized[i] * weight[i] + bias[i] for i in range(len(x))
        ]

    def _multi_head_attention(self, x, attention_params, mask=None):
        """Multi-head self-attention mechanism"""
        seq_len = len(x)

        # Linear projections for Q, K, V
        Q = self._matrix_multiply(x, attention_params["q_weight"])
        K = self._matrix_multiply(x, attention_params["k_weight"])
        V = self._matrix_multiply(x, attention_params["v_weight"])

        # Add biases
        # Add biases
        for idx in range(seq_len):
            Q[idx] = self._vector_add(Q[idx], attention_params["q_bias"])
            K[idx] = self._vector_add(K[idx], attention_params["k_bias"])
            V[idx] = self._vector_add(V[idx], attention_params["v_bias"])

        # Reshape for multi-head attention
        Q_heads = self._reshape_for_attention(Q)
        K_heads = self._reshape_for_attention(K)
        V_heads = self._reshape_for_attention(V)

        # Apply attention for each head
        attention_outputs = []
        for h in range(self.n_heads):
            q_h = Q_heads[h]
            k_h = K_heads[h]
            v_h = V_heads[h]

            # Compute attention scores
            scores = []
            for i in range(seq_len):
                row = []
                for j in range(seq_len):
                    score = 0.0
                    for k in range(self.head_dim):
                        score += q_h[i][k] * k_h[j][k]
                    score /= math.sqrt(self.head_dim)
                    row.append(score)
                scores.append(row)

            # Apply causal mask
            if mask:
                for i in range(seq_len):
                    for j in range(i + 1, seq_len):
                        scores[i][j] = float("-inf")

            # Apply softmax
            attention_weights = [self._softmax(row) for row in scores]

            # Apply attention weights to values
            attended = []
            for i in range(seq_len):
                attended_vec = [0.0] * self.head_dim
                for j in range(seq_len):
                    weight = attention_weights[i][j]
                    for k in range(self.head_dim):
                        attended_vec[k] += weight * v_h[j][k]
                attended.append(attended_vec)

            attention_outputs.append(attended)

        # Concatenate heads
        concatenated = []
        for i in range(seq_len):
            concat_vec = []
            for h in range(self.n_heads):
                concat_vec.extend(attention_outputs[h][i])
            concatenated.append(concat_vec)

        # Final linear projection
        proj = self._matrix_multiply(
            concatenated, attention_params["o_weight"]
        )
        output = []
        for i in range(seq_len):
            proj_i = proj[i]
            o_bias = attention_params["o_bias"]
            output.append(self._vector_add(proj_i, o_bias))

        return output

    def _reshape_for_attention(self, x):
        """Reshape tensor for multi-head attention"""
        seq_len = len(x)
        heads = []

        for h in range(self.n_heads):
            head_data = []
            for i in range(seq_len):
                start_idx = h * self.head_dim
                end_idx = start_idx + self.head_dim
                head_data.append(x[i][start_idx:end_idx])
            heads.append(head_data)

        return heads

    def _feed_forward(self, x, ffn_params):
        """Feed-forward network"""
        # First linear layer
        hidden = self._matrix_multiply(x, ffn_params["w1"])
        for idx in range(len(hidden)):
            hidden[idx] = self._vector_add(hidden[idx], ffn_params["b1"])

        # GELU activation
        for i, row in enumerate(hidden):
            hidden[i] = [self._gelu(val) for val in row]

        # Second linear layer
        output = self._matrix_multiply(hidden, ffn_params["w2"])
        for idx in range(len(output)):
            output[idx] = self._vector_add(output[idx], ffn_params["b2"])

        return output

    def _transformer_block(self, x, layer_idx):
        """Single transformer block"""
        # Multi-head attention with residual connection
        attn_output = self._multi_head_attention(
            x, self.attention_layers[layer_idx], mask=True
        )
        x = [self._vector_add(x[i], attn_output[i]) for i in range(len(x))]

        # Layer normalization
        x = [
            self._layer_norm(
                x[i], self.ln_weights[layer_idx], self.ln_biases[layer_idx]
            )
            for i in range(len(x))
        ]

        # Feed-forward network with residual connection
        ffn_output = self._feed_forward(x, self.ffn_layers[layer_idx])
        x = [self._vector_add(x[i], ffn_output[i]) for i in range(len(x))]

        return x

    def forward(self, input_ids):
        """Forward pass through the transformer"""
        seq_len = len(input_ids)

        # Token embeddings
        x = []
        for token_id in input_ids:
            if token_id < len(self.token_embeddings):
                x.append(self.token_embeddings[token_id][:])
            else:
                x.append([0.0] * self.d_model)

        # Add positional embeddings
        for i in range(seq_len):
            if i < len(self.pos_embeddings):
                x[i] = self._vector_add(x[i], self.pos_embeddings[i])

        # Pass through transformer layers
        for layer_idx in range(self.n_layers):
            x = self._transformer_block(x, layer_idx)

        # Final layer normalization
        for i in range(len(x)):
            ln_w = self.final_ln_weight
            ln_b = self.final_ln_bias
            x[i] = self._layer_norm(x[i], ln_w, ln_b)

        # Output projection
        logits = self._matrix_multiply(x, self.output_weight)
        logits_with_bias = []
        for i in range(len(logits)):
            logit_i = logits[i]
            out_bias = self.output_bias
            logits_with_bias.append(self._vector_add(logit_i, out_bias))
        logits = logits_with_bias

        return logits

    def generate(self, prompt, max_new_tokens=100, temperature=0.8, top_k=40):
        """Generate text using the model"""
        # Safety cap for pure-Python model: keep generation short to avoid
        # extremely slow runs. If you want larger runs, use a PyTorch/numpy
        # implementation or smaller model sizes.
        if max_new_tokens > 64:
            print(
                f"Warning: capping max_new_tokens from {max_new_tokens} to 64 "
                "for this pure‑Python demo (performance reasons)."
            )
            max_new_tokens = 64

        # Tokenize input
        input_ids = self.tokenizer.encode(prompt)

        for _ in range(max_new_tokens):
            # Get model predictions
            logits = self.forward(input_ids)

            # Get logits for the last token
            last_logits = logits[-1]

            # Apply temperature scaling
            if temperature > 0:
                last_logits = [logit / temperature for logit in last_logits]

            # Top-k sampling
            if top_k > 0:
                # Get top-k indices
                indexed_logits = []
                for i, logit in enumerate(last_logits):
                    indexed_logits.append((i, logit))
                indexed_logits.sort(key=lambda t: t[1], reverse=True)
                top_k_indices = [item[0] for item in indexed_logits[:top_k]]

                # Create filtered logits
                filtered_logits = [float("-inf")] * len(last_logits)
                for idx in top_k_indices:
                    filtered_logits[idx] = last_logits[idx]

                last_logits = filtered_logits

            # Apply softmax to get probabilities
            probs = self._softmax(last_logits)

            # Sample next token
            next_token = self._sample_from_probs(probs)

            # Add to sequence
            input_ids.append(next_token)

            # Stop if we hit end token or max length
            if (
                next_token == self.tokenizer.eos_token_id
                or len(input_ids) >= self.max_seq_len
            ):
                break

        # Decode and return
        return self.tokenizer.decode(input_ids)

    def _sample_from_probs(self, probs):
        """Sample a token index from probability distribution"""
        rand_val = random.random()
        cumsum = 0.0

        for i, prob in enumerate(probs):
            cumsum += prob
            if rand_val <= cumsum:
                return i

        return len(probs) - 1  # Fallback

    def train_step(self, input_ids, target_ids, learning_rate=1e-4):
        """Single training step (simplified)"""
    # This is a simplified training step.
    # A full implementation would require proper gradient computation and
    # backpropagation.
        logits = self.forward(input_ids)
        loss = self._compute_loss(logits, target_ids)
        return loss

    def _compute_loss(self, logits, targets):
        """Compute cross-entropy loss"""
        total_loss = 0.0
        for i, target in enumerate(targets):
            if i < len(logits):
                probs = self._softmax(logits[i])
                if target < len(probs):
                    total_loss -= math.log(max(probs[target], 1e-10))
        return total_loss / len(targets)

    def save_model(self, filepath):
        """Save model to file"""
        model_data = {
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "max_seq_len": self.max_seq_len,
            "token_embeddings": self.token_embeddings,
            "pos_embeddings": self.pos_embeddings,
            "attention_layers": self.attention_layers,
            "ffn_layers": self.ffn_layers,
            "ln_weights": self.ln_weights,
            "ln_biases": self.ln_biases,
            "output_weight": self.output_weight,
            "output_bias": self.output_bias,
            "final_ln_weight": self.final_ln_weight,
            "final_ln_bias": self.final_ln_bias,
            "tokenizer": self.tokenizer.__dict__,
        }

        with open(filepath, "wb") as f:
            pickle.dump(model_data, f)

    def load_model(self, filepath):
        """Load model from file"""
        with open(filepath, "rb") as f:
            model_data = pickle.load(f)

        # Restore model parameters
        for key, value in model_data.items():
            if key != "tokenizer":
                setattr(self, key, value)

        # Restore tokenizer
        self.tokenizer.__dict__.update(model_data["tokenizer"])


class AdvancedTokenizer:
    def __init__(self, vocab_size=50000):
        self.vocab_size = vocab_size
        self.vocab = {}
        self.inverse_vocab = {}
        self.word_counts = Counter()

        # Special tokens
        self.pad_token = "<pad>"
        self.unk_token = "<unk>"
        self.bos_token = "<bos>"
        self.eos_token = "<eos>"

        self.pad_token_id = 0
        self.unk_token_id = 1
        self.bos_token_id = 2
        self.eos_token_id = 3

        # Initialize special tokens
        self._add_special_tokens()

    def _add_special_tokens(self):
        """Add special tokens to vocabulary"""
        special_tokens = [
            self.pad_token,
            self.unk_token,
            self.bos_token,
            self.eos_token,
        ]

        for i, token in enumerate(special_tokens):
            self.vocab[token] = i
            self.inverse_vocab[i] = token

    def build_vocab(self, texts):
        """Build vocabulary from training texts"""
        # Count word frequencies
        for text in texts:
            words = self._tokenize_text(text)
            self.word_counts.update(words)

        # Get most frequent words
        most_common = self.word_counts.most_common(
            self.vocab_size - 4
        )  # Reserve space for special tokens

        # Add to vocabulary
        for i, (word, count) in enumerate(most_common):
            token_id = i + 4  # Start after special tokens
            self.vocab[word] = token_id
            self.inverse_vocab[token_id] = word

    def _tokenize_text(self, text):
        """Simple tokenization (can be enhanced with BPE, etc.)"""
        # Basic preprocessing
        text = text.lower()

        # Simple word splitting with punctuation handling
        words = []
        current_word = ""

        for char in text:
            if char.isalnum():
                current_word += char
            else:
                if current_word:
                    words.append(current_word)
                    current_word = ""
                if not char.isspace():
                    words.append(char)

        if current_word:
            words.append(current_word)

        return words

    def encode(self, text):
        """Encode text to token IDs"""
        words = self._tokenize_text(text)
        token_ids = [self.bos_token_id]  # Start with BOS token

        for word in words:
            token_id = self.vocab.get(word, self.unk_token_id)
            token_ids.append(token_id)

        token_ids.append(self.eos_token_id)  # End with EOS token
        return token_ids

    def decode(self, token_ids):
        """Decode token IDs to text"""
        words = []
        for token_id in token_ids:
            if token_id in self.inverse_vocab:
                token = self.inverse_vocab[token_id]
                if token not in [
                    self.pad_token,
                    self.bos_token,
                    self.eos_token,
                ]:
                    words.append(token)

        return " ".join(words)

    def save_vocab(self, filepath):
        """Save vocabulary to file"""
        with open(filepath, "wb") as f:
            pickle.dump(
                {
                    "vocab": self.vocab,
                    "inverse_vocab": self.inverse_vocab,
                    "word_counts": self.word_counts,
                },
                f,
            )

    def load_vocab(self, filepath):
        """Load vocabulary from file"""
        with open(filepath, "rb") as f:
            data = pickle.load(f)
            self.vocab = data["vocab"]
            self.inverse_vocab = data["inverse_vocab"]
            self.word_counts = data["word_counts"]


# Usage example
def create_advanced_llm():
    """Create and demonstrate the advanced LLM"""
    # Initialize model
    # Demo: if PyTorch + tokenizer wrappers are available, use them for a
    # fast demo. Otherwise, fall back to the pure-Python toy model above.
    training_texts = [
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning is a subset of artificial intelligence.",
        (
            "Natural language processing enables computers to understand "
            "human language."
        ),
        "Deep learning models can generate human-like text.",
        "Transformers revolutionized the field of NLP.",
        "Attention mechanisms help models focus on relevant information.",
        "Large language models can perform various tasks.",
        "Neural networks learn patterns from data.",
    ]

    if _TORCH_AVAILABLE:
        print("Using PyTorch TransformerLM demo (fast)")
        # Build tokenizer and vocab
        tok = HFTokenizerWrapper(vocab_size=2000)
        tok.build_from_texts(training_texts)

        # small model for demo
        model = TransformerLM(
            vocab_size=tok.vocab_size,
            d_model=64,
            n_heads=4,
            n_layers=2,
            dim_ff=256,
            max_seq_len=128,
        )

        # Run a small generation using sample_sequence
        print("Building vocabulary (tokenizer)...")
        prompt = "Machine learning is"
        enc = tok.encode(prompt)
        import torch

        device = torch.device("cpu")
        model.to(device)
        input_ids = torch.tensor([enc], dtype=torch.long, device=device)
        gen = sample_sequence(
            model,
            input_ids,
            max_new_tokens=20,
            temperature=0.8,
            top_k=40,
            device=device,
        )
        out_ids = gen[0].tolist()
        print(f"Input: {prompt}")
        print(f"Generated: {tok.decode(out_ids)}")
        return model

    # fallback: pure-Python toy model
    print("Using pure-Python AdvancedTransformerLLM demo (slow)")
    model = AdvancedTransformerLLM(
        vocab_size=1024,
        d_model=64,
        n_heads=4,
        n_layers=2,
        max_seq_len=128,
    )

    # Build vocabulary
    print("Building vocabulary...")
    model.tokenizer.build_vocab(training_texts)

    # Generate text
    print("Generating text...")
    prompt = "Machine learning is"
    generated_text = model.generate(prompt, max_new_tokens=20, temperature=0.8)

    print(f"Input: {prompt}")
    print(f"Generated: {generated_text}")

    return model


# Create and run the model
if __name__ == "__main__":
    model = create_advanced_llm()

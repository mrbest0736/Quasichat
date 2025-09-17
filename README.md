# Quasichat (prototype)

This repository contains a toy transformer implementation and a migration
scaffold to a real PyTorch-based Transformer language model.

Key files

- `pytorch_model.py` — PyTorch GPT-style `TransformerLM` implementation.
- `tokenizer_hf.py` — Wrapper for Hugging Face `tokenizers` with a small
  `SimpleCharTokenizer` fallback and optional `transformers.AutoTokenizer`
  interoperability.
- `train_example.py` — Small demo that builds a tokenizer, creates the model,
  and runs a quick forward/train step.
- `train_loop.py` — Reusable training helpers: `train_one_step`, `smoke_train`,
  a simple LR scheduler, AMP support, and checkpoint saving.
- `generate.py` — Command-line generation using a saved checkpoint and
  sampling controls (temperature, top-k, top-p).
- `requirements.txt` — Python dependencies (e.g. `torch`, `tokenizers`, `black`).
- `tests/` — Basic unit tests for model, tokenizer, and training utilities.
- `.github/workflows/ci.yml` — CI workflow that runs `pytest` and `black --check`.

Quick start (Windows PowerShell)

1. Install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

2. Run the quick demo:

   ```powershell
   python train_example.py
   ```

Train smoke run

```powershell
python train_loop.py --steps 5
```

Generate from a prompt (after saving a checkpoint):

```powershell
python generate.py --prompt "Machine learning is" --max-new-tokens 30 \
  --top-k 40 --temperature 0.8
```

CI

A GitHub Actions workflow is provided at `.github/workflows/ci.yml` which runs
the test suite and a format check (`black --check`) on pushes and PRs.

Notes

- This project is an educational scaffold. It demonstrates a path from a
  toy implementation to a PyTorch-based Transformer LM, and includes basic
  training and generation code. It's not production-ready but is usable as a
  starting point for experiments.

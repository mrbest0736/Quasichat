from typing import List

try:
    from tokenizers import (
        Tokenizer,
        models,
        trainers,
        pre_tokenizers,
        processors,
    )

    _HF_AVAILABLE = True
except Exception:
    _HF_AVAILABLE = False

try:
    from transformers import AutoTokenizer

    _TRANSFORMERS_AVAILABLE = True
except Exception:
    _TRANSFORMERS_AVAILABLE = False


class SimpleCharTokenizer:
    """Very small fallback tokenizer to use if `tokenizers` is not available.

    Tokenizes on whitespace and characters, builds a vocab mapping.
    """

    def __init__(self, vocab_size=30000):
        self.vocab_size = vocab_size
        self.vocab = {"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3}
        self.inv_vocab = {v: k for k, v in self.vocab.items()}
        self.next_id = max(self.vocab.values()) + 1

    def build(self, texts: List[str]):
        cnt = {}
        for t in texts:
            for ch in t:
                cnt[ch] = cnt.get(ch, 0) + 1
        for ch, _ in sorted(cnt.items(), key=lambda kv: -kv[1]):
            if self.next_id >= self.vocab_size:
                break
            if ch not in self.vocab:
                self.vocab[ch] = self.next_id
                self.inv_vocab[self.next_id] = ch
                self.next_id += 1

    def encode(self, text: str):
        ids = [self.vocab.get("<bos>")]
        for ch in text:
            ids.append(self.vocab.get(ch, self.vocab.get("<unk>")))
        ids.append(self.vocab.get("<eos>"))
        return ids

    def decode(self, ids: List[int]):
        toks = [self.inv_vocab.get(i, "<unk>") for i in ids]
        # strip special tokens
        remove_set = {"<bos>", "<eos>", "<pad>"}
        return "".join([t for t in toks if t not in remove_set])


class HFTokenizerWrapper:
    def __init__(self, vocab_size=30000):
        self.vocab_size = vocab_size
        self.tokenizer = None
        self.fallback = SimpleCharTokenizer(vocab_size=vocab_size)
        # special token ids (fallback)
        self.pad_token = "<pad>"
        self.unk_token = "<unk>"
        self.bos_token = "<bos>"
        self.eos_token = "<eos>"

    def build_from_texts(self, texts: List[str], save_path: str = None):
        # Prefer the `transformers` AutoTokenizer if available (easier
        # interop), otherwise fall back to the fast `tokenizers` library, and
        # otherwise use the simple python fallback.
        if _TRANSFORMERS_AVAILABLE:
            # train a tokenizer via tokenizers and load into transformers? For
            # simplicity, use a pretrained small tokenizer if available.
            try:
                # try a common small tokenizer
                self.tokenizer = AutoTokenizer.from_pretrained(
                    "distilbert-base-uncased"
                )
                # try to record vocab size for downstream model sizing
                try:
                    self.vocab_size = getattr(
                        self.tokenizer, "vocab_size", None
                    ) or len(self.tokenizer)
                except Exception:
                    pass
                # map special ids if present
                self.pad_token_id = (
                    getattr(self.tokenizer, "pad_token_id", 0) or 0
                )
                self.unk_token_id = (
                    getattr(self.tokenizer, "unk_token_id", 1) or 1
                )
                self.bos_token_id = (
                    getattr(self.tokenizer, "bos_token_id", 2) or 2
                )
                self.eos_token_id = (
                    getattr(self.tokenizer, "eos_token_id", 3) or 3
                )
                if save_path:
                    self.tokenizer.save_pretrained(save_path)
                return
            except Exception:
                # fall through to tokenizers
                pass

        if _HF_AVAILABLE:
            tokenizer = Tokenizer(models.BPE())
            tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel()
            trainer = trainers.BpeTrainer(
                vocab_size=self.vocab_size,
                special_tokens=["<pad>", "<unk>", "<bos>", "<eos>"],
            )
            tokenizer.train_from_iterator(texts, trainer=trainer)
            tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)
            self.tokenizer = tokenizer
            # record special ids if available
            try:
                self.pad_token_id = tokenizer.token_to_id(self.pad_token)
                self.unk_token_id = tokenizer.token_to_id(self.unk_token)
                self.bos_token_id = tokenizer.token_to_id(self.bos_token)
                self.eos_token_id = tokenizer.token_to_id(self.eos_token)
            except Exception:
                self.pad_token_id = 0
                self.unk_token_id = 1
                self.bos_token_id = 2
                self.eos_token_id = 3
            if save_path:
                tokenizer.save(save_path)
        else:
            self.fallback.build(texts)
            # fallback ids
            self.pad_token_id = self.fallback.vocab.get(self.pad_token, 0)
            self.unk_token_id = self.fallback.vocab.get(self.unk_token, 1)
            self.bos_token_id = self.fallback.vocab.get(self.bos_token, 2)
            self.eos_token_id = self.fallback.vocab.get(self.eos_token, 3)

    def save(self, path: str):
        # If we have a transformers AutoTokenizer instance, prefer its
        # save_pretrained API which writes multiple files (vocab/config).
        if _TRANSFORMERS_AVAILABLE and self.tokenizer is not None:
            try:
                # transformers' tokenizers expose save_pretrained
                self.tokenizer.save_pretrained(path)
                return
            except Exception:
                # fall through to tokenizers or fallback
                pass

        if _HF_AVAILABLE and self.tokenizer is not None:
            # The fast `tokenizers` library has a `save` method that writes
            # a single JSON file.
            try:
                self.tokenizer.save(path)
                return
            except Exception:
                pass
        else:
            # save fallback vocab
            import json

            with open(path, "w", encoding="utf-8") as f:
                json.dump(self.fallback.vocab, f, ensure_ascii=False, indent=2)

    def load(self, path: str):
        # Prefer loading a transformers AutoTokenizer (directory with
        # tokenizer files) when available. Otherwise try fast `tokenizers`
        # single-file loader. If neither is present, load the JSON fallback.
        if _TRANSFORMERS_AVAILABLE:
            try:
                # AutoTokenizer.from_pretrained accepts a path to a folder
                # created by `save_pretrained`.
                self.tokenizer = AutoTokenizer.from_pretrained(path)
                # try to record vocab size for downstream model sizing
                try:
                    self.vocab_size = getattr(
                        self.tokenizer, "vocab_size", None
                    ) or len(self.tokenizer)
                except Exception:
                    pass
                # map special ids if present
                self.pad_token_id = (
                    getattr(self.tokenizer, "pad_token_id", 0) or 0
                )
                self.unk_token_id = (
                    getattr(self.tokenizer, "unk_token_id", 1) or 1
                )
                self.bos_token_id = (
                    getattr(self.tokenizer, "bos_token_id", 2) or 2
                )
                self.eos_token_id = (
                    getattr(self.tokenizer, "eos_token_id", 3) or 3
                )
                return
            except Exception:
                # fall through to tokenizers or fallback
                pass

        if _HF_AVAILABLE:
            try:
                self.tokenizer = Tokenizer.from_file(path)
                try:
                    tok = self.tokenizer
                    self.pad_token_id = tok.token_to_id(self.pad_token)
                    self.unk_token_id = tok.token_to_id(self.unk_token)
                    self.bos_token_id = tok.token_to_id(self.bos_token)
                    self.eos_token_id = tok.token_to_id(self.eos_token)
                except Exception:
                    self.pad_token_id = 0
                    self.unk_token_id = 1
                    self.bos_token_id = 2
                    self.eos_token_id = 3
                return
            except Exception:
                pass
        else:
            import json

            with open(path, "r", encoding="utf-8") as f:
                vocab = json.load(f)
            self.fallback.vocab = vocab
            self.fallback.inv_vocab = {int(v): k for k, v in vocab.items()}
            self.pad_token_id = self.fallback.vocab.get(self.pad_token, 0)
            self.unk_token_id = self.fallback.vocab.get(self.unk_token, 1)
            self.bos_token_id = self.fallback.vocab.get(self.bos_token, 2)
            self.eos_token_id = self.fallback.vocab.get(self.eos_token, 3)

    def encode(self, text: str):
        if _HF_AVAILABLE and self.tokenizer is not None:
            enc = self.tokenizer.encode(text)
            ids = [self.bos_token_id]
            # `tokenizers` returns an Encoding object with `.ids`; HF
            # transformers tokenizers may return a plain list of ids.
            try:
                ids_list = enc.ids
            except Exception:
                # assume it's already a list
                ids_list = list(enc)
            ids.extend(ids_list)
            ids.append(self.eos_token_id)
            return ids
        else:
            return self.fallback.encode(text)

    def decode(self, ids: List[int]):
        if _HF_AVAILABLE and self.tokenizer is not None:
            # remove bos/eos if present
            remove_set = {self.bos_token_id, self.eos_token_id}
            clean = [i for i in ids if i not in remove_set]
            try:
                return self.tokenizer.decode(clean)
            except Exception:
                # some tokenizer objects expect a list of ints; ensure list
                return self.tokenizer.decode(list(clean))
        else:
            return self.fallback.decode(ids)

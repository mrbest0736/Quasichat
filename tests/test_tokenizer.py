from tokenizer_hf import SimpleCharTokenizer, HFTokenizerWrapper


def test_simple_char_tokenizer_roundtrip():
    texts = ["hello world", "goodbye"]
    t = SimpleCharTokenizer(vocab_size=50)
    t.build(texts)
    ids = t.encode("hello world")
    assert isinstance(ids, list)
    out = t.decode(ids)
    assert "hello" in out


def test_hf_wrapper_fallback_roundtrip(tmp_path):
    texts = ["alpha beta", "gamma delta"]
    wrapper = HFTokenizerWrapper(vocab_size=40)
    # Force fallback path by calling fallback directly
    wrapper.fallback.build(texts)
    wrapper.pad_token_id = wrapper.fallback.vocab.get("<pad>", 0)
    wrapper.unk_token_id = wrapper.fallback.vocab.get("<unk>", 1)
    wrapper.bos_token_id = wrapper.fallback.vocab.get("<bos>", 2)
    wrapper.eos_token_id = wrapper.fallback.vocab.get("<eos>", 3)

    s = "alpha beta"
    ids = wrapper.encode(s)
    assert isinstance(ids, list)
    dec = wrapper.decode(ids)
    assert "alpha" in dec

    # Test save/load fallback vocab
    p = tmp_path / "vocab.json"
    wrapper.save(str(p))
    neww = HFTokenizerWrapper(vocab_size=40)
    neww.load(str(p))
    ids2 = neww.fallback.encode(s)
    assert isinstance(ids2, list)

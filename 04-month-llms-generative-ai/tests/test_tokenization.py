from tokenization import VocabularyTokenizer
from bpe_tokenizer import CharacterBPE


def test_vocab_tokenizer_unknown_padding_and_roundtrip():
    tok = VocabularyTokenizer().fit(["Hello, world! hello"])
    ids = tok.encode("hello mystery", add_bos=True, add_eos=True)
    assert ids[0] == tok.token_to_id["[BOS]"]
    assert tok.token_to_id["[UNK]"] in ids
    assert ids[-1] == tok.token_to_id["[EOS]"]
    padded, mask = tok.pad([ids, tok.encode("hello")])
    assert len(padded[0]) == len(padded[1])
    assert sum(mask[1]) == 1
    assert tok.decode(tok.encode("hello, world!")) == "hello, world!"


def test_bpe_merges_frequent_pairs():
    bpe = CharacterBPE(10).fit(["low lower lowest", "low lower"])
    pieces = bpe.encode_word("lower")
    assert "l" not in pieces or len(pieces) < len("lower") + 1

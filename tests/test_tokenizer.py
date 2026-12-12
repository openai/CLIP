import clip
from clip.simple_tokenizer import SimpleTokenizer


def test_decode_token_tensor():
    tokenizer = SimpleTokenizer()
    text = "a photo of a cat"
    ids = tokenizer.encode(text)
    row = clip.tokenize([text])[0]

    # Exclude the start/end markers and padding.
    assert tokenizer.decode(row[1:1 + len(ids)]) == tokenizer.decode(ids)
    assert tokenizer.decode(row[:0]) == ""

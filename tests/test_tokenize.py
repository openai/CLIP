import pytest

import clip


@pytest.mark.parametrize("texts", ["hello", []])
@pytest.mark.parametrize("context_length", [0, -1])
@pytest.mark.parametrize("truncate", [True, False])
def test_nonpositive_context_length(texts, context_length, truncate):
    with pytest.raises(ValueError, match="context_length"):
        clip.tokenize(texts, context_length=context_length, truncate=truncate)


def test_single_token_truncation_keeps_end_token():
    end_token = clip.tokenize("")[0, 1]
    tokens = clip.tokenize("hello", context_length=1, truncate=True)
    assert tokens.shape == (1, 1)
    assert tokens[0, 0] == end_token

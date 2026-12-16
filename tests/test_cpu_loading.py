import pytest
import torch

import clip
from clip.model import CLIP


@pytest.mark.parametrize("device", ["cpu", "cpu:0", torch.device("cpu", 0)])
def test_cpu_load_uses_float32(tmp_path, monkeypatch, device):
    model = CLIP(
        embed_dim=32, image_resolution=16, vision_layers=1, vision_width=64,
        vision_patch_size=8, context_length=8, vocab_size=32,
        transformer_width=64, transformer_heads=1, transformer_layers=1,
    )
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    monkeypatch.setattr(torch.jit, "load", lambda *args, **kwargs: model)

    loaded, _ = clip.load(str(checkpoint), device=device)
    assert loaded.dtype == torch.float32

from torch import randn, tensor

from URA_pytorch import URA, WAV

def test_ura():
    wav = WAV(dim = 32, depth = 2, heads = 4, dim_head = 8, ff_dim_inner = 64)
    model = URA(wav = wav)

    tokens = randn(2, 12, 32)
    expert_ids = tensor([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]).expand(2, -1)

    out = model(tokens, expert_ids = expert_ids)
    assert out.shape == tokens.shape

    out.sum().backward()

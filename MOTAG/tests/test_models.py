"""CPU inference checks; no datasets or training required."""
from pathlib import Path
from types import SimpleNamespace
import sys
import torch
from torch_sparse import SparseTensor
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from motag import build_model, profiles


def sample(width):
    idx = torch.arange(8)
    row = torch.cat([idx, idx, idx])
    col = torch.cat([idx, idx.roll(1), idx.roll(-1)])
    adj = SparseTensor(row=row, col=col, value=torch.ones(24), sparse_sizes=(8, 8))
    mask = torch.rand(8, 5) > 0.25
    mask[0] = False
    mask[1] = True
    return SimpleNamespace(x=torch.randn(8, width * 3), text=torch.randn(8, 5, 768),
                           text_mask=mask, adj=adj)


@torch.no_grad()
def test_profiles():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    assert len(profiles()) == 14
    for name, cfg in profiles().items():
        data = sample(cfg['kwargs']['omics_dim'])
        model = build_model(name).eval()
        logits = model(data)[0]
        assert logits.shape == (8,) and torch.isfinite(logits).all(), name
        data.text[:, 3:] += 99
        data.text[~data.text_mask] -= 77
        assert torch.equal(logits, model(data)[0]), name


if __name__ == '__main__':
    test_profiles()
    print('14 CPU inference and text masking checks passed')

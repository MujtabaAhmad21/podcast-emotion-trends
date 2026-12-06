"""Context model (advanced component): the centre clip attends over a window of neighbouring clips.

Input per clip: embeddings of clips i-k ... i+k of the same episode (missing / no-text neighbours are masked).
  1. each embedding -> Linear(768, 256) + ReLU, plus a learned position vector (one per offset)
  2. 'attn'    : the centre clip is the query, the whole window the keys/values (4-head attention)
     'average' : the centre vector plus the plain masked mean of the window (no attention)
  3. LayerNorm(centre + context) -> dropout -> Linear(256, n_classes)
k = 0 gives a window of one clip = the no-context baseline with the same layers.
"""
import numpy as np
import torch
from torch import nn


class Ctx(nn.Module):
    def __init__(self, d, n_classes, k, variant="attn", h=256, heads=4, p=0.3):
        super().__init__()
        self.k, self.variant, self.W = k, variant, 2 * k + 1
        self.proj = nn.Linear(d, h)
        self.pos = nn.Parameter(torch.randn(self.W, h) * 0.02)
        self.att = nn.MultiheadAttention(h, heads, batch_first=True, dropout=0.1) if variant == "attn" else None
        self.norm = nn.LayerNorm(h)
        self.drop = nn.Dropout(p)
        self.out = nn.Linear(h, n_classes)

    def forward(self, x, mask, return_att=False):
        # x: (B, W, d) standardised embeddings; mask: (B, W) True where the neighbour exists
        z = torch.relu(self.proj(x)) + self.pos
        c = z[:, self.k:self.k + 1]                                  # centre clip (B, 1, h)
        w = None
        if self.variant == "attn":
            a, w = self.att(c, z, z, key_padding_mask=~mask, need_weights=True, average_attn_weights=True)
        else:
            m = mask.unsqueeze(-1).float()
            a = (z * m).sum(1, keepdim=True) / m.sum(1, keepdim=True)
        o = self.out(self.drop(self.norm(c + a).squeeze(1)))
        return (o, w.squeeze(1)) if return_att else o


def window_index(ep_ids, valid, k):
    """(n, 2k+1) row indices of the neighbours of every row; -1 where the neighbour is in another episode,
    outside the table, or has no usable text. Rows must be sorted by episode, then by time."""
    n = len(ep_ids)
    idx = np.arange(n)[:, None] + np.arange(-k, k + 1)[None, :]
    c = np.clip(idx, 0, n - 1)
    ok = (idx >= 0) & (idx < n) & (ep_ids[c] == ep_ids[:, None]) & valid[c]
    return np.where(ok, idx, -1)


@torch.no_grad()
def predict(model, Xall, nbr, rows, batch=2048, return_att=False):
    """Xall: (n+1, d) tensor whose LAST row is zeros (used for missing neighbours)."""
    model.eval()
    n = Xall.shape[0] - 1
    probs, atts = [], []
    for i in range(0, len(rows), batch):
        ix = torch.tensor(nbr[rows[i:i + batch]])
        mask = ix >= 0
        ix = torch.where(mask, ix, torch.full_like(ix, n))
        if return_att:
            o, w = model(Xall[ix], mask, return_att=True)
            atts.append(w.numpy())
        else:
            o = model(Xall[ix], mask)
        probs.append(torch.softmax(o, 1).numpy())
    return (np.concatenate(probs), np.concatenate(atts)) if return_att else np.concatenate(probs)

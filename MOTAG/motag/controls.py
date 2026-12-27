import torch
from torch import nn
import torch.nn.functional as F
from .model import GCNEncoder, Classifier


class Control(nn.Module):
    def __init__(self, mode, **kw):
        super().__init__()
        self.mode = mode
        self.dropout = kw['dropout']
        h = kw['hidden']
        self.codes = tuple(kw['active_codes'])
        self.dim = kw['omics_dim']
        if mode != 'text_only':
            self.encoders = nn.ModuleDict({c: GCNEncoder(self.dim, h) for c in self.codes})
            self.score = nn.Sequential(nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 1))
        if mode != 'omics_only':
            self.text_projection = nn.Sequential(nn.Linear(768, h), nn.LayerNorm(h))
        if mode == 'concat':
            self.concat_projection = nn.Linear(2*h, h)
        self.classifier = Classifier(h, kw['classifier_hidden'], self.dropout)

    def forward(self, data):
        if self.mode != 'text_only':
            views = torch.stack([self.encoders[c](data.x[:,i*self.dim:(i+1)*self.dim], data.adj)
                                 for i,c in enumerate(self.codes)], 1)
            views = F.dropout(views, self.dropout, self.training)
            weights = torch.softmax(self.score(views), 1)
            omics = (weights*views).sum(1)
        if self.mode != 'omics_only':
            mask = data.text_mask[:,:3].bool()
            clean = data.text[:,:3].masked_fill(~mask.unsqueeze(-1), 0)
            blocks = self.text_projection(clean).masked_fill(~mask.unsqueeze(-1), 0)
            text = blocks.sum(1)/mask.sum(1,keepdim=True).clamp_min(1).to(blocks.dtype)
        if self.mode == 'concat':
            features = F.relu(self.concat_projection(torch.cat([omics,text], -1)))
        else:
            features = omics if self.mode == 'omics_only' else text
        return self.classifier(features, data.adj), None, None

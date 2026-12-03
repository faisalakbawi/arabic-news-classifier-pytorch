import torch, torch.nn as nn, torch.nn.functional as F

EMB, FILTERS = 128, 128

class TextCNN(nn.Module):
    def __init__(self, v, n):
        super().__init__()
        self.emb = nn.Embedding(v, EMB, padding_idx=0)
        self.convs = nn.ModuleList(nn.Conv1d(EMB, FILTERS, k) for k in (2, 3, 4))
        self.drop = nn.Dropout(0.5)
        self.fc = nn.Linear(FILTERS * 3, n)
    def forward(self, x):
        e = self.emb(x).transpose(1, 2)
        h = torch.cat([F.relu(c(e)).max(dim=2).values for c in self.convs], dim=1)
        return self.fc(self.drop(h))


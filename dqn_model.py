import torch
import torch.nn as nn
import torch.nn.functional as F

class DQN(nn.Module):
    def __init__(self, input_dim=144, num_actions=436):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, num_actions),
        )

    def forward(self, cards):

        ranks = cards[..., 0].long()
        suits = cards[..., 1].long()
        debuffs = cards[..., 6].float().unsqueeze(-1)

        rank_onehot = F.one_hot(ranks, num_classes=13).float()
        suit_onehot = F.one_hot(suits, num_classes=4).float()

        x = torch.cat([rank_onehot, suit_onehot, debuffs], dim=-1)
        x = x.flatten(start_dim=1)

        return self.network(x)

#TODO May want to consider nn.Embedding

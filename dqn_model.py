import torch
import torch.nn as nn
import torch.nn.functional as F

class DQN(nn.Module):
    def __init__(self, input_dim=144, context_dim=26, num_actions=436):
        super().__init__()

        self.input_dim = input_dim
        self.context_dim = context_dim

        self.network = nn.Sequential(
            nn.Linear(input_dim + context_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, num_actions),
        )

    def forward(self, cards, context):
        # Observation card rank/suit fields are normalized to [0, 1], not
        # integer class IDs. Convert back before one-hot encoding.
        # Balatro's rank IDs are 2..14, normalized by 14 in the observation.
        ranks = ((cards[..., 0] * 14).round().long() - 2).clamp(0, 12)
        suits = (cards[..., 1] * 3).round().long().clamp(0, 3)
        rank_onehot = F.one_hot(ranks, num_classes=13).float()
        suit_onehot = F.one_hot(suits, num_classes=4).float()
        # Padded card rows are all zero; don't represent them as a real 2 of
        # the first suit. The original input uses the debuff flag as its scalar.
        present = (cards.abs().sum(dim=-1, keepdim=True) > 0).float()
        rank_onehot = rank_onehot * present
        suit_onehot = suit_onehot * present
        debuffs = cards[..., 6:7].float()
        x = torch.cat([rank_onehot, suit_onehot, debuffs], dim=-1).flatten(start_dim=1)

        context = context.float().reshape(cards.shape[0], self.context_dim)
        return self.network(torch.cat([x, context], dim=1))

#TODO May want to consider nn.Embedding

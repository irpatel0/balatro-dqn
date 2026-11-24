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

        #turns normalized [0, 1] ranks into [0, 12] for ranks 2-Ace
        ranks = ((cards[..., 0] * 14).round().long() - 2).clamp(0, 12)

        #turns normalized [0, 1] suits into [0, 3] for the 4 suits
        suits = (cards[..., 1] * 3).round().long().clamp(0, 3)
        rank_onehot = F.one_hot(ranks, num_classes=13).float()
        suit_onehot = F.one_hot(suits, num_classes=4).float()
        
        #if the card has a 0 sum, it must mean that it is a padded card
        present = (cards.abs().sum(dim=-1, keepdim=True) > 0).float()

        #clear out any onehots where the card is padded
        rank_onehot = rank_onehot * present
        suit_onehot = suit_onehot * present

        #get whether the card has been debuffed
        debuffs = cards[..., 6:7].float()

        #turn this card context into a 8*18 (card X feature) representation
        x = torch.cat([rank_onehot, suit_onehot, debuffs], dim=-1).flatten(start_dim=1)

        #append the game context and pass through model
        context = context.float().reshape(cards.shape[0], self.context_dim)
        return self.network(torch.cat([x, context], dim=1))

#TODO May want to consider nn.Embedding

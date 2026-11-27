import torch
import torch.nn as nn
class DQN(nn.Module):
    def __init__(self, card_context_dim=144, game_context_dim=26, joker_context_dim=150, score_context_dim=218, num_actions=436):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(
                card_context_dim
                + game_context_dim
                + joker_context_dim
                + score_context_dim,
                256,
            ),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, num_actions),
        )

    def forward(self, cards, game, jokers, scores):
        batch_size = cards.shape[0]
        
        cards = cards.float().reshape(batch_size, -1)
        game = game.float().reshape(batch_size, -1)
        jokers = jokers.float().reshape(batch_size, -1)
        scores = scores.float().reshape(batch_size, -1)

        return self.network(torch.cat([cards, game, jokers, scores], dim=1))

#TODO May want to consider nn.Embedding

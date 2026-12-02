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

        #second head for score and clear context
        self.local_context = nn.Linear(256, 16)
        self.local_inputs = nn.Linear(2, 16, bias=False)
        self.local_output = nn.Linear(16, 1, bias=False)
        nn.init.zeros_(self.local_output.weight)

    def forward(self, cards, game, jokers, scores):
        #extract the game state
        cards, game, jokers, scores = (x.float().flatten(1) for x in (cards, game, jokers, scores))

        #pass the game state through the main network and generate Q-scores for each action
        features = torch.cat((cards, game, jokers, scores), dim=1)
        for index in range(len(self.network) - 1):
            features = self.network[index](features)
        base_q = self.network[-1](features)

        #Gets a flag for each playing action on whether it will pass the blind
        clears = (scores >= 1).to(scores.dtype)
        inputs = torch.stack((scores, clears), dim=-1)

        #fuse the global context with the value of each playing hand
        local = (self.local_context(features).unsqueeze(1) + self.local_inputs(inputs)).relu()

        #get a Q-value addition for each of the playing hands
        correction = self.local_output(local).squeeze(-1)
        num_plays = scores.size(1)

        #Add the Q-value updates to the playing hands, leave the discards untouched
        return torch.cat((base_q[:, :num_plays] + correction, base_q[:, num_plays:]), dim=1)

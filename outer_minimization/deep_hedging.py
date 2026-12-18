import torch
from torch import nn

from hedging.hedging_gains import hedging_loss
from hedging.risk_measures import oce_loss

class DeepHedging:
    def __init__(
        self,
        model,
        loss_fn,
        learning_rate = 1e-3,
        w0 = 0.0
    ):
        self.model = model
        self.loss_fn = loss_fn

        self.w = nn.Parameter(torch.tensor(
            w0,
            dtype = next(model.parameters()).dtype,
            device = next(model.parameters()).device
        ))

        self.optimizer = torch.optim.Adam(
            [
                {"params": self.model.parameters()},
                {"params": [self.w]}
            ],
            lr=learning_rate
        )

    def train_step(self, states, prices, trading_times, payoff):
        self.model.train()
        self.optimizer.zero_grad()

        holdings = self.model(states, trading_times)

        losses = hedging_loss(holdings, prices, payoff)

        objective = oce_loss(
            losses, self.w, self.loss_fn
        ).mean()

        objective.backward()
        self.optimizer.step()

        return objective.item()
    

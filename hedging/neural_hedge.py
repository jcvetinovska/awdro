import torch
from torch import nn


class NeuralHedge(nn.Module):

    def __init__(
        self,
        state_dim,
        n_assets,
        hidden_dim = 16
    ):
        super().__init__()

        self.state_dim = state_dim
        self.n_assets = n_assets
        self.hidden_dim = hidden_dim

        # memory net learns what information to retain
        self.memory_net = nn.Sequential(
            nn.Linear(1 + state_dim + hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # hedge_net learns how to trade using that information
        self.hedge_net = nn.Sequential(
            nn.Linear(1 + state_dim + hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, n_assets)
        )

    def step(self, t, state, hidden, dt):
        # t is the current time
        #state he current market state
        #hidden the current memory
        #dt the length of the trading interval

        features = torch.cat((t, state, hidden), dim = 1)

        #compute hedge
        hedge = self.hedge_net(features)

        #update hidden state
        next_hidden = hidden + dt * self.memory_net(features)

        return hedge, next_hidden

    #initialize memory to vector of 0s
    def initial_hidden(self, state):
        return state.new_zeros((state.shape[0], self.hidden_dim))

    def forward(self, states, trading_times):
        batch_size = states.shape[0]
        n_steps = states.shape[1] -1 

        #initialize the memory, states [:, 0, :] extracts the initial market state of every trajectory
        hidden = self.initial_hidden(states[:, 0 , :])
        hedges = []

        #recurrent loop
        for i in range(n_steps):
            state = states[:, i, :]

            t = trading_times[i].expand(batch_size,1)
            dt = trading_times[i+1] - trading_times[i]

            hedge, hidden = self.step(t, state, hidden, dt)

            hedges.append(hedge)


        return torch.stack(hedges, dim=1)


        
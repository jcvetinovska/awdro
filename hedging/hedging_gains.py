import torch
"""
A note on dimensions:
    - prices have shape (batch_size, n_steps + 1, n_assets)
    - price increments (batch_size, n_steps, n_assets)
    - holdings (batch_size, n_steps, n_assets)
    - gains (batch_size, n_steps, n_assets)
    - return value (batch_size,)
"""

def trading_gains(holdings, prices):
    price_increments = prices[:, 1:, :] - prices[:, :-1, :]

    gains = holdings * price_increments

    return gains.sum(dim=(1, 2))

def hedging_loss(holdings, prices, payoff):
    gains = trading_gains(holdings, prices)

    return payoff - gains
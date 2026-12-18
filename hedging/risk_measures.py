# Define general OCEs instead of committing to a single risk measure

import torch

"""
losses: financial losses across trajectories
w: scalar optimization variable
"""
def oce_loss(losses, w, loss_fn):
    return w + loss_fn(losses - w)

def cvar_loss(x, alpha=0.95):
    return torch.relu(x) / (1 - alpha)

def entropic_loss(x, gamma=1.0):
    return torch.expm1(gamma * x) / gamma


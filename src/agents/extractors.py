"""Feature extractors for SB3. Default: MLP over the flattened window.
LSTM/CNN variants are provided for E5 (config option, DECISIONS D6)."""
from __future__ import annotations
import torch
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

class MLPFeatureExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: spaces.Box, features_dim: int = 256):
        super().__init__(observation_space, features_dim)
        n = int(observation_space.shape[0])
        self.net = nn.Sequential(nn.Linear(n, 256), nn.ReLU(), nn.Linear(256, features_dim), nn.ReLU())
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)

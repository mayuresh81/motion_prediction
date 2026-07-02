from __future__ import annotations

from torch import nn


class MLP(nn.Module):
    """
    Multi-Layer Perceptron (MLP) with two fully connected hidden layers.

    Designed for regression on fixed-size feature vectors.

    Arguments:
        input_size (int):           Number of input features per time step.
        hidden_dim (int):           Number of neurons in hidden layers.
        output_size (int):          Size of the output prediction vector.
        past_history (int):         Number of past timesteps used as input.
        prediction_horizon (int):   Number of future steps to predict.
        dropout (float):            Dropout probability for regularization.
    """

    def __init__(
        self,
        input_size: int,
        hidden_dim: int,
        output_size: int,
        past_history: int,
        prediction_horizon: int,
        dropout: float,
    ) -> None:
        super().__init__()

        self.layers = nn.Sequential(
            nn.Linear(input_size * past_history, hidden_dim),
            nn.ReLU(True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_size * prediction_horizon),
        )

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.layers(x)
        return x

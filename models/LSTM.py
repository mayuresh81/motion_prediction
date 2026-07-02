from __future__ import annotations

import torch
from torch import nn


class LSTM(nn.Module):
    """
    Long Short-Term Memory (LSTM) network for sequence modeling, designed for regression on
    fixed-size feature vectors and makes predictions overs a defined horizon.

    Args:
        input_size (int):           Number of input features per time step.
        hidden_size (int):          Number of features in the hidden state.
        num_layers (int):           Number of stacked LSTM layers.
        output_size (int):          Dimension of the output prediction vector.
        prediction_horizon (int):   Number of future time steps to predict.
        dropout (float):            Dropout probability applied between LSTM layers.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        output_size: int,
        prediction_horizon: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size
        self.prediction_horizon = prediction_horizon
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(
            in_features=hidden_size,
            out_features=self.output_size * self.prediction_horizon,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        # Initialize h0 and c0 with the correct dimensions
        h0 = torch.zeros(
            self.num_layers,
            batch_size,
            self.hidden_size,
            dtype=x.dtype,
            device=x.device,
        )
        c0 = torch.zeros(
            self.num_layers,
            batch_size,
            self.hidden_size,
            dtype=x.dtype,
            device=x.device,
        )
        out, _ = self.lstm(x, (h0, c0))
        prediction = self.fc(out[:, -1, :])
        prediction = prediction.view(
            x.size(0), self.output_size * self.prediction_horizon
        )
        return prediction

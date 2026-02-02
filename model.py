from __future__ import annotations

import torch
import torch.nn as nn


class LinearQNet(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        super().__init__()
        self.linear_1 = nn.Linear(input_size, hidden_size)
        self.linear_2 = nn.Linear(hidden_size, hidden_size)
        self.linear_3 = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.linear_1(x))
        x = torch.relu(self.linear_2(x))
        return self.linear_3(x)


class ConvQNet(nn.Module):
    def __init__(self, input_shape: tuple[int, int, int], hidden_size: int, output_size: int):
        super().__init__()
        in_channels, height, width = input_shape
        self.conv_1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.conv_2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv_3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)

        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, height, width)
            conv_out = self._forward_conv(dummy)
            conv_size = int(conv_out.view(1, -1).shape[1])

        self.fc_1 = nn.Linear(conv_size, hidden_size)
        self.fc_2 = nn.Linear(hidden_size, output_size)

    def _forward_conv(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.conv_1(x))
        x = torch.relu(self.conv_2(x))
        x = torch.relu(self.conv_3(x))
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._forward_conv(x)
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc_1(x))
        return self.fc_2(x)
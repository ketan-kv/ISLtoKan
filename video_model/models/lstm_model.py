"""
Bidirectional LSTM / GRU Model for Sign Language Sequence Recognition.

Input shape : (Batch_Size, T_max, Feature_Dim=345)
Output shape: (Batch_Size, Num_Classes)
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class SignLanguageLSTM(nn.Module):
    """
    Bidirectional LSTM with input linear projection, LayerNorm, and packed sequence processing.

    Parameters
    ----------
    input_dim : int
        Input feature dimension per frame (default: 345).
    hidden_dim : int
        Hidden dimension of the LSTM (default: 256).
    num_layers : int
        Number of stacked LSTM layers (default: 2).
    num_classes : int
        Number of output word classes (default: 262).
    bidirectional : bool
        Whether to use a bidirectional LSTM (default: True).
    dropout : float
        Dropout probability (default: 0.3).
    """

    def __init__(
        self,
        input_dim: int = 345,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_classes: int = 262,
        bidirectional: bool = True,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_classes = num_classes
        self.bidirectional = bidirectional

        # 1. Feature Projection & LayerNorm
        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # 2. Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Output dimension multiplier (2 for bidirectional)
        lstm_out_dim = hidden_dim * 2 if bidirectional else hidden_dim

        # 3. Classifier Head
        self.classifier = nn.Sequential(
            nn.Linear(lstm_out_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(
        self, features: torch.Tensor, lengths: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass.

        Parameters
        ----------
        features : torch.Tensor
            Padded feature tensor of shape (B, T_max, input_dim).
        lengths : torch.Tensor
            Unpadded sequence lengths of shape (B,).

        Returns
        -------
        logits : torch.Tensor
            Output logits of shape (B, num_classes).
        """
        B, T, D = features.shape

        # 1. Linear Projection: (B, T, 345) -> (B, T, hidden_dim)
        x = self.projection(features)

        # Ensure lengths are CPU int64 for pack_padded_sequence
        cpu_lengths = lengths.cpu().to(torch.int64)

        # Enforce minimum length of 1 and maximum length of T for packing
        cpu_lengths = torch.clamp(cpu_lengths, min=1, max=T)

        # Pack padded sequence for efficient & accurate RNN processing
        packed_x = pack_padded_sequence(
            x, cpu_lengths, batch_first=True, enforce_sorted=False
        )

        # 2. LSTM Pass
        packed_out, (hn, cn) = self.lstm(packed_x)

        # Unpack output: (B, T, lstm_out_dim)
        out, _ = pad_packed_sequence(packed_out, batch_first=True)

        # 3. Global Mean Pooling over actual valid frames (ignoring padded steps)
        # Create mask: (B, T, 1)
        mask = (
            torch.arange(out.size(1), device=features.device).expand(B, out.size(1))
            < cpu_lengths.to(features.device).unsqueeze(1)
        ).unsqueeze(2).float()

        masked_out = out * mask
        sum_out = masked_out.sum(dim=1)
        valid_lens = cpu_lengths.to(features.device).unsqueeze(1).clamp(min=1).float()
        pooled = sum_out / valid_lens  # (B, lstm_out_dim)

        # 4. Classification Logits
        logits = self.classifier(pooled)  # (B, num_classes)
        return logits

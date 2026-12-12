#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""cMeth model architecture.

The complete network and its custom convolution/attention layers are defined in
this file. Layer names, parameter names, tensor shapes, and forward operations
are retained for compatibility with the released checkpoints.
"""
from __future__ import annotations

import copy
import math
import torch
from torch import nn
import torch.nn.functional as F

# The original configuration used combined=False, so all regional weights are
# trainable. This constant preserves that setting without a separate config file.
TRAINABLE_REGION_WEIGHTS = True

from torch import nn
import torch

class Conv1d_location_specific(nn.Module):
    """
    Custom 1D convolutional layer with position-specific weighting.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, weight_learning=False):
        super(Conv1d_location_specific, self).__init__()

        # Initialize weight parameter if weight learning is enabled
        self.weight = None
        if weight_learning:
            # Learnable weights initialized with predefined values
            # self.weight = nn.Parameter(torch.tensor([0.18, 0.64, 0.18]))
            self.weight = nn.Parameter(torch.tensor([1/3, 1/3, 1/3]))
            if not TRAINABLE_REGION_WEIGHTS:
                self.weight.requires_grad_(False)
            else:
                self.weight.requires_grad_(True)

        self.kernel_size = kernel_size
        self.stride = stride
        self.weight_learning = weight_learning

        # Three separate Conv1d layers for different regions of input
        self.conv1d_1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding)  
        self.conv1d_2 = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding)
        self.conv1d_3 = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding)

    def forward(self, vector, non_important_site, important_site):
        """
        Forward pass for location-specific Conv1d with weighted outputs.
        """
        if self.weight_learning:
            # Ensure indices are valid
            num = vector.size(2)
            assert 0 <= non_important_site <= important_site <= num, "Invalid site indices"

            # Apply convolutions to different sections of the input
            output_1 = self.conv1d_1(vector[:, :, 0:non_important_site])
            output_2 = self.conv1d_2(vector[:, :, non_important_site:important_site])
            output_3 = self.conv1d_3(vector[:, :, important_site:num])

            # Concatenate weighted outputs along the feature dimension
            output = torch.cat([self.weight[0] * output_1,
                                self.weight[1] * output_2,
                                self.weight[2] * output_3], dim=2)
        else:
            # Default behavior or raise error if not handled
            raise ValueError("Weight learning is disabled, provide an alternative behavior.")

        return output


import copy
import math
import torch
from torch import nn
import torch.nn.functional as F

class different_Self_Attention(nn.Module):
    """
    Custom self-attention layer with optional position-specific weighting.
    """
    def __init__(self, d_model, nhead, weight=False):
        super(different_Self_Attention, self).__init__()

        # Initialize weight parameter if weight learning is enabled
        if weight:
            # Learnable weights initialized with predefined values
            # self.weight = nn.Parameter(torch.tensor([0.18, 0.64, 0.18]))
            self.weight = nn.Parameter(torch.tensor([1/3, 1/3, 1/3]))
            if not TRAINABLE_REGION_WEIGHTS:
                self.weight.requires_grad_(False)
            else:
                self.weight.requires_grad_(True)
        else:
            self.weight = None

        # Initialize parameters and layers
        self.attention_probs = None
        self.nhead = nhead  # Number of attention heads

        # Linear layers to compute Q, K, V
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)

        # Softmax for attention scores normalization
        self.softmax = nn.Softmax(dim=1)

        # Normalization factor for scaled dot-product attention
        self._norm_fact = 1 / math.sqrt(d_model // nhead)

    def forward(self, encoder_outputs, func_lr=None):
        """
        Forward pass for the custom self-attention layer.
        """
        # Get batch size, sequence length (num), and model dimensionality (d_model)
        batch, num, d_model = encoder_outputs.shape
        num_heads = self.nhead
        d_head_model = d_model // num_heads

        # Calculate Q, K, V matrices
        Q = self.w_q(encoder_outputs)
        K = self.w_k(encoder_outputs)
        V = self.w_v(encoder_outputs)

        # Apply position-specific weights if specified
        if self.weight is not None:
            # Split Q, K, V into non-important and important sections
            Q_b_1 = Q[:, 0:10, :]
            Q_a = Q[:, 10:31, :]
            Q_b_2 = Q[:, 31:41, :]
            K_b_1 = K[:, 0:10, :]
            K_a = K[:, 10:31, :]
            K_b_2 = K[:, 31:41, :]
            V_b_1 = V[:, 0:10, :]
            V_a = V[:, 10:31, :]
            V_b_2 = V[:, 31:41, :]

            # Concatenate weighted Q, K, Vself.weight
            Q = torch.concat([self.weight[0] * Q_b_1,
                              self.weight[1] * Q_a,
                              self.weight[2] * Q_b_2], dim=1)
            K = torch.concat([self.weight[0] * K_b_1,
                              self.weight[1] * K_a,
                              self.weight[2] * K_b_2], dim=1)
            V = torch.concat([self.weight[0] * V_b_1,
                              self.weight[1] * V_a,
                              self.weight[2] * V_b_2], dim=1)

        # Reshape Q, K, V for multi-head attention and transpose for batch processing
        Q = Q.reshape(batch, num, num_heads, d_head_model).transpose(1, 2)
        K = K.reshape(batch, num, num_heads, d_head_model).transpose(1, 2)
        V = V.reshape(batch, num, num_heads, d_head_model).transpose(1, 2)

        # Compute scaled dot-product attention scores
        attention_sorces = torch.matmul(Q, K.transpose(-1, -2)) * self._norm_fact
        
        global attention_map
        attention_map = attention_sorces.mean(dim=(0, 1))

        # Apply softmax to get attention probabilities
        self.attention_probs = nn.Softmax(dim=-1)(attention_sorces)

        # Compute attention output
        out = torch.matmul(self.attention_probs, V)
        out = out.transpose(1, 2).reshape(batch, num, d_model)  # Reshape back to original size

        return out

class FeedForward(nn.Module):
    """
    Position-wise FeedForward layer with dropout and ReLU activation.
    """
    def __init__(self, hidden_size, d_ff=2048, dropout=0.1):
        super().__init__()
        self.linear_1 = nn.Linear(hidden_size, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear_2 = nn.Linear(d_ff, hidden_size)

    def forward(self, x):
        # Apply feedforward network with dropout and ReLU activation
        x = self.dropout(F.relu(self.linear_1(x)))
        x = self.linear_2(x)
        return x

class Norm(nn.Module):
    """
    Layer normalization module.
    """
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()

        # Initialize parameters for normalization
        self.size = hidden_size
        self.alpha = nn.Parameter(torch.ones(self.size))
        self.bias = nn.Parameter(torch.zeros(self.size))
        self.eps = eps

    def forward(self, x):
        # Apply layer normalization
        norm = self.alpha * (x - x.mean(dim=-1, keepdim=True)) / (x.std(dim=-1, keepdim=True) + self.eps) + self.bias
        return norm

class Transformer_Different_Attention_EncoderLayer(nn.Module):
    """
    Custom Transformer Encoder layer with different self-attention.
    """
    def __init__(self, d_model, norm_in_channels, dim_feedforward, nhead, dropout=0.1, threshold_value=False, weight=False):
        super().__init__()
        self.norm_1 = Norm(norm_in_channels)  # First layer normalization
        self.norm_2 = Norm(norm_in_channels)  # Second layer normalization
        self.attn = different_Self_Attention(d_model, nhead, weight=weight)  # Custom self-attention layer
        self.ff = FeedForward(norm_in_channels, dim_feedforward)  # Feedforward network
        self.dropout_1 = nn.Dropout(dropout)  # Dropout for attention output
        self.dropout_2 = nn.Dropout(dropout)  # Dropout for feedforward output
        self.threshold_value = threshold_value  # Apply threshold to output if True

    def forward(self, x, func_lr=None):
        # Normalize input and apply self-attention
        x2 = self.norm_1(x)
        x = x + self.dropout_1(self.attn(x2, func_lr=func_lr))

        # Normalize output and apply feedforward network
        x2 = self.norm_2(x)

        # Apply threshold if specified
        if self.threshold_value:
            mask = x2 < 0.15
            x2[mask] = 0

        # Add feedforward output to input
        x = x + self.dropout_2(self.ff(x2))
        return x

def get_clones(module, N):
    """
    Create N identical layers (deep copies).
    """
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])

class Transformer_Different_Attention_Encoder(nn.Module):
    """
    Transformer Encoder with different self-attention mechanism.
    """
    def __init__(self, d_model, norm_in_channels, N, dim_feedforward, nhead, threshold_value=False, weight=False):
        super().__init__()
        self.N = N  # Number of encoder layers
        # Create N encoder layers with custom self-attention
        self.layers = get_clones(
            Transformer_Different_Attention_EncoderLayer(d_model, norm_in_channels, dim_feedforward, nhead,
                                                         threshold_value=threshold_value, weight=weight), N)
        self.norm = Norm(norm_in_channels)  # Final normalization layer

    def forward(self, x, func_lr=None):
        # Pass input through each encoder layer
        for i in range(self.N):
            x = self.layers[i](x, func_lr=func_lr)
        # Apply final normalization
        x = self.norm(x)
        return x


class CMeth(nn.Module):
    def __init__(self, in_channels, out_channels, use_spectic_conv1d=False, use_spectic_transformer=False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        if use_spectic_conv1d:
            self.conv1D = Conv1d_location_specific(in_channels=4, out_channels=64, kernel_size=3, padding=1, stride=1,
                                      weight_learning=True)
        else:
            self.conv1D = nn.Conv1d(in_channels, 64, kernel_size=3, padding=1, stride=1)

        self.bn = nn.BatchNorm1d(64)
        self.relu = nn.ReLU()
        self.conv2D = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=(2, 3), padding=(0, 1))
        self.bn_2 = nn.BatchNorm1d(64)

        if use_spectic_conv1d:
            self.conv1D_2 = Conv1d_location_specific(in_channels=64, out_channels=64, kernel_size=1, stride=1, padding=0,
                                        weight_learning=True)
        else:
            self.conv1D_2 = nn.Conv1d(in_channels=64, out_channels=64, kernel_size=1, stride=1, padding=0)
        # self.conv1D_2 = nn.Conv1d(in_channels=64, out_channels=64, kernel_size=1, padding=0, stride=1)

        self.bn_3 = nn.BatchNorm1d(64)

        if use_spectic_transformer:
            self.transformer = Transformer_Different_Attention_Encoder(d_model=64,
                                                      norm_in_channels=64,
                                                      N=1,
                                                      dim_feedforward=8,
                                                      nhead=2,
                                                      weight=True)
        else:
            self.transformer = nn.Sequential(
                nn.TransformerEncoderLayer(d_model=64, nhead=2, dim_feedforward=8, batch_first=True),
                # nn.TransformerEncoderLayer(d_model=64, nhead=8, dim_feedforward=8, batch_first=True),
            )
        # self.Bide = nn.LSTM(input_size=64, dropout=0.5, num_layers=8, hidden_size=64, batch_first=True)

        self.dropout = nn.Dropout(0.5)
        self.flat = nn.Flatten()
        self.fc = nn.Sequential(
            nn.Linear(1312 * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, self.out_channels),
        )

        self.use_spectic_conv1d = use_spectic_conv1d
        self.use_spectic_transformerEncoder = use_spectic_transformer


    def forward(self, x: torch.Tensor, partner: torch.Tensor):
        """Identical original architecture; only SFC partner source changes."""
        if x.shape != partner.shape:
            raise ValueError(f"x/partner shape mismatch: {x.shape} vs {partner.shape}")
        x = x.transpose(1, 2)
        y = partner.transpose(1, 2)

        # Spec Conv
        if self.use_spectic_conv1d:
            x = self.conv1D(x, non_important_site=10, important_site=31)
            y = self.conv1D(y, non_important_site=10, important_site=31)
        else:
            x = self.conv1D(x)
            y = self.conv1D(y)

        x = self.bn(x)
        y = self.bn(y)
        x = self.relu(x)
        y = self.relu(y)
        x = torch.stack([x, y], dim=1)
        x = x.transpose(1, 2)

        # Adver Conv
        x = self.conv2D(x)
        x = x.squeeze(2)
        x = self.bn_2(x)
        x = self.relu(x)
        
        # Spec Conv 2
        if self.use_spectic_conv1d:
            x = self.conv1D_2(x, non_important_site=10, important_site=31)
        else:
            x = self.conv1D_2(x)
        x = self.bn_3(x)
        x = self.relu(x)

        x = x.transpose(1, 2)

        # Transformer
        x = self.transformer(x)
        
        x = self.dropout(x)
        x = self.flat(x)
        y = x
        x = self.fc(x)
        
        return x, y


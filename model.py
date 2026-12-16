"""cMeth: region-specific convolution, sample coupling and region-aware attention."""

import copy
import math

import torch
import torch.nn.functional as F
from torch import nn


TRAINABLE_REGION_WEIGHTS = True


class RegionSpecificConv1d(nn.Module):
    """Region-specific convolution (RSC) with learnable regional weights."""

    def __init__(
        self, in_channels, out_channels, kernel_size, stride, padding,
        weight_learning=False,
    ):
        super().__init__()
        self.weight = None
        if weight_learning:
            self.weight = nn.Parameter(torch.tensor([1 / 3, 1 / 3, 1 / 3]))
            self.weight.requires_grad_(TRAINABLE_REGION_WEIGHTS)

        self.kernel_size = kernel_size
        self.stride = stride
        self.weight_learning = weight_learning
        self.conv1d_1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding)
        self.conv1d_2 = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding)
        self.conv1d_3 = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding)

    def forward(self, vector, non_important_site, important_site):
        if not self.weight_learning:
            raise ValueError("Weight learning is disabled, provide an alternative behavior.")

        num = vector.size(2)
        assert 0 <= non_important_site <= important_site <= num, "Invalid site indices"
        upstream = self.conv1d_1(vector[:, :, :non_important_site])
        core = self.conv1d_2(vector[:, :, non_important_site:important_site])
        downstream = self.conv1d_3(vector[:, :, important_site:num])

        return torch.cat(
            [self.weight[0] * upstream, self.weight[1] * core,
             self.weight[2] * downstream],
            dim=2,
        )


class RegionAwareSelfAttention(nn.Module):
    """Multi-head self-attention with regional weighting of queries, keys and values."""

    def __init__(self, d_model, nhead, weight=False):
        super().__init__()
        if weight:
            self.weight = nn.Parameter(torch.tensor([1 / 3, 1 / 3, 1 / 3]))
            self.weight.requires_grad_(TRAINABLE_REGION_WEIGHTS)
        else:
            self.weight = None

        self.attention_probs = None
        self.nhead = nhead
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.softmax = nn.Softmax(dim=1)
        self._norm_fact = 1 / math.sqrt(d_model // nhead)

    def _weight_regions(self, tensor):
        return torch.concat(
            [self.weight[0] * tensor[:, :10, :],
             self.weight[1] * tensor[:, 10:31, :],
             self.weight[2] * tensor[:, 31:41, :]],
            dim=1,
        )

    def forward(self, encoder_outputs, func_lr=None):
        batch, num, d_model = encoder_outputs.shape
        num_heads = self.nhead
        d_head_model = d_model // num_heads

        Q = self.w_q(encoder_outputs)
        K = self.w_k(encoder_outputs)
        V = self.w_v(encoder_outputs)
        if self.weight is not None:
            Q = self._weight_regions(Q)
            K = self._weight_regions(K)
            V = self._weight_regions(V)

        Q = Q.reshape(batch, num, num_heads, d_head_model).transpose(1, 2)
        K = K.reshape(batch, num, num_heads, d_head_model).transpose(1, 2)
        V = V.reshape(batch, num, num_heads, d_head_model).transpose(1, 2)
        attention_scores = torch.matmul(Q, K.transpose(-1, -2)) * self._norm_fact

        global attention_map
        attention_map = attention_scores.mean(dim=(0, 1))
        self.attention_probs = nn.Softmax(dim=-1)(attention_scores)
        out = torch.matmul(self.attention_probs, V)
        return out.transpose(1, 2).reshape(batch, num, d_model)


class FeedForward(nn.Module):
    """Position-wise feed-forward network."""

    def __init__(self, hidden_size, d_ff=2048, dropout=0.1):
        super().__init__()
        self.linear_1 = nn.Linear(hidden_size, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear_2 = nn.Linear(d_ff, hidden_size)

    def forward(self, x):
        x = self.dropout(F.relu(self.linear_1(x)))
        return self.linear_2(x)


class Norm(nn.Module):
    """Feature normalization used by the original Transformer."""

    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.size = hidden_size
        self.alpha = nn.Parameter(torch.ones(self.size))
        self.bias = nn.Parameter(torch.zeros(self.size))
        self.eps = eps

    def forward(self, x):
        return (
            self.alpha * (x - x.mean(dim=-1, keepdim=True))
            / (x.std(dim=-1, keepdim=True) + self.eps)
            + self.bias
        )


class RegionAwareEncoderLayer(nn.Module):
    """Region-aware Transformer encoder layer."""

    def __init__(
        self, d_model, norm_in_channels, dim_feedforward, nhead,
        dropout=0.1, threshold_value=False, weight=False,
    ):
        super().__init__()
        self.norm_1 = Norm(norm_in_channels)
        self.norm_2 = Norm(norm_in_channels)
        self.attn = RegionAwareSelfAttention(d_model, nhead, weight=weight)
        self.ff = FeedForward(norm_in_channels, dim_feedforward)
        self.dropout_1 = nn.Dropout(dropout)
        self.dropout_2 = nn.Dropout(dropout)
        self.threshold_value = threshold_value

    def forward(self, x, func_lr=None):
        x2 = self.norm_1(x)
        x = x + self.dropout_1(self.attn(x2, func_lr=func_lr))
        x2 = self.norm_2(x)
        if self.threshold_value:
            mask = x2 < 0.15
            x2[mask] = 0
        return x + self.dropout_2(self.ff(x2))


def get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


class RegionAwareEncoder(nn.Module):
    """Region-aware Transformer (RAT)."""

    def __init__(
        self, d_model, norm_in_channels, N, dim_feedforward, nhead,
        threshold_value=False, weight=False,
    ):
        super().__init__()
        self.N = N
        self.layers = get_clones(
            RegionAwareEncoderLayer(
                d_model, norm_in_channels, dim_feedforward, nhead,
                threshold_value=threshold_value, weight=weight,
            ),
            N,
        )
        self.norm = Norm(norm_in_channels)

    def forward(self, x, func_lr=None):
        for i in range(self.N):
            x = self.layers[i](x, func_lr=func_lr)
        return self.norm(x)


class CMeth(nn.Module):
    """RSC → SFC → RSC → RAT → methylation classification."""

    def __init__(
        self, in_channels, out_channels,
        use_spectic_conv1d=False, use_spectic_transformer=False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        # First RSC module (shared by the target and reference sequences).
        if use_spectic_conv1d:
            self.conv1D = RegionSpecificConv1d(
                in_channels=4, out_channels=64, kernel_size=3,
                padding=1, stride=1, weight_learning=True,
            )
        else:
            self.conv1D = nn.Conv1d(in_channels, 64, kernel_size=3, padding=1, stride=1)
        self.bn = nn.BatchNorm1d(64)
        self.relu = nn.ReLU()

        # Sample feature coupling (SFC).
        self.conv2D = nn.Conv2d(64, 64, kernel_size=(2, 3), padding=(0, 1))
        self.bn_2 = nn.BatchNorm1d(64)

        # Second RSC module.
        if use_spectic_conv1d:
            self.conv1D_2 = RegionSpecificConv1d(
                in_channels=64, out_channels=64, kernel_size=1,
                stride=1, padding=0, weight_learning=True,
            )
        else:
            self.conv1D_2 = nn.Conv1d(64, 64, kernel_size=1, stride=1, padding=0)
        self.bn_3 = nn.BatchNorm1d(64)

        # Region-aware Transformer (RAT).
        if use_spectic_transformer:
            self.transformer = RegionAwareEncoder(
                d_model=64, norm_in_channels=64, N=1,
                dim_feedforward=8, nhead=2, weight=True,
            )
        else:
            self.transformer = nn.Sequential(
                nn.TransformerEncoderLayer(
                    d_model=64, nhead=2, dim_feedforward=8, batch_first=True,
                ),
            )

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
        """Return class logits and the representation of the target-reference pair."""
        if x.shape != partner.shape:
            raise ValueError(f"x/partner shape mismatch: {x.shape} vs {partner.shape}")

        # RSC1: encode target and reference sequences independently.
        x = x.transpose(1, 2)
        y = partner.transpose(1, 2)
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

        # SFC: combine the two feature maps using a 2D convolution.
        x = torch.stack([x, y], dim=1)
        x = x.transpose(1, 2)
        x = self.conv2D(x)
        x = x.squeeze(2)
        x = self.bn_2(x)
        x = self.relu(x)

        # RSC2: refine the coupled representation.
        if self.use_spectic_conv1d:
            x = self.conv1D_2(x, non_important_site=10, important_site=31)
        else:
            x = self.conv1D_2(x)
        x = self.bn_3(x)
        x = self.relu(x)

        # RAT and classification.
        x = x.transpose(1, 2)
        x = self.transformer(x)
        x = self.dropout(x)
        representation = self.flat(x)
        logits = self.fc(representation)
        return logits, representation


def build_model() -> CMeth:
    """Construct the complete cMeth model used in the benchmarks."""
    return CMeth(4, 2, use_spectic_conv1d=True, use_spectic_transformer=True)


# Legacy class names retained for compatibility with existing imports.
Conv1d_location_specific = RegionSpecificConv1d
different_Self_Attention = RegionAwareSelfAttention
Transformer_Different_Attention_EncoderLayer = RegionAwareEncoderLayer
Transformer_Different_Attention_Encoder = RegionAwareEncoder

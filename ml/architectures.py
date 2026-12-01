"""
PyTorch Neural Network Architectures for Movie Review Sentiment Analysis.

Implements the four neural architectures analyzed in the revised thesis:
1. DeepSentimentANN: Feedforward MLP over masked mean+max pooled embeddings.
2. StandardLSTMClassifier: Unidirectional LSTM baseline (used to reproduce
   and diagnose the overfitting phenomenon reported in the original thesis).
3. BiLSTMAttentionClassifier: Bidirectional LSTM with Additive Self-Attention
   providing calibrated predictions and token-level explainability weights.
4. CNNBiLSTMHybridClassifier: Multi-kernel 1D-CNN local n-gram extractor
   stacked with a BiLSTM + Attention encoder.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdditiveAttention(nn.Module):
    """Bahdanau-style additive self-attention with sequence padding mask."""

    def __init__(self, hidden_dim: int, attn_dim: int = 64) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_dim, attn_dim)
        self.scorer = nn.Linear(attn_dim, 1, bias=False)

    def forward(
        self, hidden_states: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # hidden_states: (B, T, H), mask: (B, T) boolean
        energies = self.scorer(torch.tanh(self.proj(hidden_states))).squeeze(-1)  # (B, T)
        energies = energies.masked_fill(~mask, -1e9)
        weights = F.softmax(energies, dim=1)  # (B, T)
        context = torch.bmm(weights.unsqueeze(1), hidden_states).squeeze(1)  # (B, H)
        return context, weights


class DeepSentimentANN(nn.Module):
    """
    Artificial Neural Network (Multi-Layer Perceptron) over masked mean+max
    token embeddings with LayerNorm, GELU activation, and Dropout.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 96,
        hidden_dim: int = 128,
        dropout: float = 0.35,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.emb_drop = nn.Dropout(dropout * 0.6)
        self.net = nn.Sequential(
            nn.Linear(embed_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.8),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self, input_ids: torch.Tensor, return_attention: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor | None]:
        mask = input_ids != self.pad_idx  # (B, T)
        emb = self.emb_drop(self.embedding(input_ids))  # (B, T, E)
        mask_f = mask.unsqueeze(-1).float()
        lengths = mask_f.sum(dim=1).clamp(min=1.0)
        mean_pool = (emb * mask_f).sum(dim=1) / lengths
        masked_emb = emb.masked_fill(~mask.unsqueeze(-1), -1e9)
        max_pool = masked_emb.max(dim=1).values
        # Guard all-pad edge case
        has_tokens = mask.any(dim=1, keepdim=True)
        max_pool = torch.where(has_tokens, max_pool, torch.zeros_like(max_pool))
        feats = torch.cat([mean_pool, max_pool], dim=-1)
        logits = self.net(feats).squeeze(-1)
        if return_attention:
            # Uniform normalized token contribution proxy for interface parity
            attn = mask_f.squeeze(-1) / lengths
            return logits, attn
        return logits, None


class StandardLSTMClassifier(nn.Module):
    """Unidirectional LSTM baseline matching the original thesis formulation."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 96,
        hidden_dim: int = 96,
        dropout: float = 0.0,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.emb_drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.head_drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(
        self, input_ids: torch.Tensor, return_attention: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor | None]:
        mask = input_ids != self.pad_idx
        emb = self.emb_drop(self.embedding(input_ids))
        out, _ = self.lstm(emb)
        lengths = mask.sum(dim=1).clamp(min=1) - 1
        batch_idx = torch.arange(input_ids.size(0), device=input_ids.device)
        last_hidden = out[batch_idx, lengths]
        logits = self.fc(self.head_drop(last_hidden)).squeeze(-1)
        if return_attention:
            attn = mask.float() / mask.float().sum(dim=1, keepdim=True).clamp(min=1.0)
            return logits, attn
        return logits, None


class BiLSTMAttentionClassifier(nn.Module):
    """
    Regularized Bidirectional LSTM with Additive Self-Attention.
    Produces calibrated sentiment logits and normalized token attention weights.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 96,
        hidden_dim: int = 96,
        dropout: float = 0.35,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.emb_drop = nn.Dropout(dropout * 0.7)
        self.bilstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.norm = nn.LayerNorm(hidden_dim * 2)
        self.attention = AdditiveAttention(hidden_dim * 2, attn_dim=64)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, 64),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
            nn.Linear(64, 1),
        )

    def forward(
        self, input_ids: torch.Tensor, return_attention: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor | None]:
        mask = input_ids != self.pad_idx
        emb = self.emb_drop(self.embedding(input_ids))
        seq_out, _ = self.bilstm(emb)
        seq_out = self.norm(seq_out)
        context, attn_weights = self.attention(seq_out, mask)
        logits = self.classifier(context).squeeze(-1)
        return (logits, attn_weights) if return_attention else (logits, None)


class CNNBiLSTMHybridClassifier(nn.Module):
    """
    Hybrid 1D-CNN + BiLSTM + Attention Architecture.
    Multi-scale 1D convolutions (k=3, 5) capture local n-gram sentiment phrases
    before sequential modeling with BiLSTM and attention pooling.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 96,
        conv_channels: int = 64,
        hidden_dim: int = 80,
        dropout: float = 0.35,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.emb_drop = nn.Dropout(dropout * 0.7)
        self.conv3 = nn.Conv1d(embed_dim, conv_channels // 2, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(embed_dim, conv_channels // 2, kernel_size=5, padding=2)
        self.conv_norm = nn.LayerNorm(conv_channels)
        self.bilstm = nn.LSTM(
            conv_channels,
            hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.attention = AdditiveAttention(hidden_dim * 2, attn_dim=64)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, 64),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
            nn.Linear(64, 1),
        )

    def forward(
        self, input_ids: torch.Tensor, return_attention: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor | None]:
        mask = input_ids != self.pad_idx
        emb = self.emb_drop(self.embedding(input_ids))  # (B, T, E)
        x_t = emb.transpose(1, 2)  # (B, E, T)
        c3 = F.gelu(self.conv3(x_t))
        c5 = F.gelu(self.conv5(x_t))
        conv_out = torch.cat([c3, c5], dim=1).transpose(1, 2)  # (B, T, C)
        conv_out = self.conv_norm(conv_out)
        seq_out, _ = self.bilstm(conv_out)
        context, attn_weights = self.attention(seq_out, mask)
        logits = self.classifier(context).squeeze(-1)
        return (logits, attn_weights) if return_attention else (logits, None)


MODEL_REGISTRY: Dict[str, type[nn.Module]] = {
    "ann_mlp": DeepSentimentANN,
    "std_lstm": StandardLSTMClassifier,
    "bilstm_attention": BiLSTMAttentionClassifier,
    "cnn_bilstm_hybrid": CNNBiLSTMHybridClassifier,
}


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters in a PyTorch module."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

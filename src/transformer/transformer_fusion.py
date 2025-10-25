"""
Transformer-based Multimodal Fusion

Implements Transformer-based fusion with confidence-weighted attention
mechanisms for multimodal biomedical sensor data.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging

from .attention_mechanisms import MultiHeadAttention, CrossModalAttention
from .tokenization import SignalTokenizer

logger = logging.getLogger(__name__)


class TransformerFusion(nn.Module):
    """
    Transformer-based Multimodal Fusion Network
    
    Implements confidence-weighted fusion using Transformer architecture
    with multi-head attention and cross-modal attention mechanisms.
    """
    
    def __init__(
        self,
        input_dim: int = 64,
        hidden_dim: int = 128,
        num_heads: int = 8,
        num_layers: int = 6,
        max_seq_length: int = 1000,
        device: str = "cpu"
    ):
        """
        Initialize Transformer fusion network.
        
        Args:
            input_dim: Input dimension for each modality
            hidden_dim: Hidden dimension for the transformer
            num_heads: Number of attention heads
            num_layers: Number of transformer layers
            max_seq_length: Maximum sequence length
            device: Device for computation
        """
        super(TransformerFusion, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.max_seq_length = max_seq_length
        self.device = device
        
        # Tokenization
        self.tokenizer = SignalTokenizer(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            max_seq_length=max_seq_length
        )
        
        # Positional encoding
        self.pos_encoding = self._create_positional_encoding(max_seq_length, hidden_dim)
        
        # Transformer layers
        self.transformer_layers = nn.ModuleList([
            TransformerLayer(hidden_dim, num_heads) 
            for _ in range(num_layers)
        ])
        
        # Cross-modal attention
        self.cross_modal_attention = CrossModalAttention(hidden_dim, num_heads)
        
        # Output projection
        self.output_projection = nn.Linear(hidden_dim, input_dim)
        
        # Confidence weighting
        self.confidence_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
        
        logger.info(f"Initialized TransformerFusion: {input_dim}->{hidden_dim}, "
                   f"{num_heads} heads, {num_layers} layers")
    
    def _create_positional_encoding(self, max_length: int, hidden_dim: int) -> torch.Tensor:
        """Create positional encoding for transformer."""
        pe = torch.zeros(max_length, hidden_dim)
        position = torch.arange(0, max_length, dtype=torch.float).unsqueeze(1)
        
        div_term = torch.exp(torch.arange(0, hidden_dim, 2).float() * 
                           (-np.log(10000.0) / hidden_dim))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        return pe.unsqueeze(0)
    
    def forward(
        self, 
        signals: Dict[str, torch.Tensor],
        confidence_scores: Optional[Dict[str, torch.Tensor]] = None
    ) -> torch.Tensor:
        """
        Forward pass through the transformer fusion network.
        
        Args:
            signals: Dictionary of signal tensors by modality
            confidence_scores: Optional confidence scores for weighting
            
        Returns:
            Fused signal tensor
        """
        batch_size = list(signals.values())[0].size(0)
        
        # Tokenize signals
        tokenized_signals = {}
        for modality, signal in signals.items():
            tokens = self.tokenizer(signal)
            tokenized_signals[modality] = tokens
        
        # Add positional encoding
        seq_length = tokenized_signals[list(tokenized_signals.keys())[0]].size(1)
        pos_enc = self.pos_encoding[:, :seq_length, :].to(self.device)
        
        # Process each modality through transformer layers
        modality_embeddings = {}
        for modality, tokens in tokenized_signals.items():
            # Add positional encoding
            x = tokens + pos_enc
            
            # Apply transformer layers
            for layer in self.transformer_layers:
                x = layer(x)
            
            modality_embeddings[modality] = x
        
        # Cross-modal attention
        fused_embeddings = self.cross_modal_attention(modality_embeddings)
        
        # Apply confidence weighting if provided
        if confidence_scores is not None:
            confidence_weights = torch.stack([
                confidence_scores[modality] for modality in modality_embeddings.keys()
            ], dim=-1)
            confidence_weights = F.softmax(confidence_weights, dim=-1)
            
            # Weighted combination
            weighted_embeddings = torch.zeros_like(fused_embeddings)
            for i, modality in enumerate(modality_embeddings.keys()):
                weighted_embeddings += confidence_weights[:, :, i:i+1] * modality_embeddings[modality]
            
            fused_embeddings = weighted_embeddings
        
        # Global average pooling
        fused_representation = torch.mean(fused_embeddings, dim=1)
        
        # Output projection
        output = self.output_projection(fused_representation)
        
        return output
    
    def fuse(self, signals: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Fuse multimodal signals using transformer architecture.
        
        Args:
            signals: Dictionary of signal tensors by modality
            
        Returns:
            Fused signal tensor
        """
        return self.forward(signals)
    
    def get_attention_weights(self, signals: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Get attention weights for interpretability.
        
        Args:
            signals: Dictionary of signal tensors by modality
            
        Returns:
            Dictionary of attention weights by layer
        """
        attention_weights = {}
        
        # Tokenize signals
        tokenized_signals = {}
        for modality, signal in signals.items():
            tokens = self.tokenizer(signal)
            tokenized_signals[modality] = tokens
        
        # Process through layers and collect attention weights
        x = tokenized_signals[list(tokenized_signals.keys())[0]]
        for i, layer in enumerate(self.transformer_layers):
            x, attn_weights = layer(x, return_attention=True)
            attention_weights[f'layer_{i}'] = attn_weights
        
        return attention_weights


class TransformerLayer(nn.Module):
    """Single transformer layer with multi-head attention."""
    
    def __init__(self, hidden_dim: int, num_heads: int):
        super(TransformerLayer, self).__init__()
        
        self.attention = MultiHeadAttention(hidden_dim, num_heads)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        
        self.feed_forward = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.ReLU(),
            nn.Linear(hidden_dim * 4, hidden_dim)
        )
    
    def forward(self, x: torch.Tensor, return_attention: bool = False) -> torch.Tensor:
        """Forward pass through transformer layer."""
        # Self-attention
        attn_output, attn_weights = self.attention(x, x, x)
        x = self.norm1(x + attn_output)
        
        # Feed-forward
        ff_output = self.feed_forward(x)
        x = self.norm2(x + ff_output)
        
        if return_attention:
            return x, attn_weights
        return x

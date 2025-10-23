import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from typing import List, Tuple

class IntentDataset(Dataset):
    """Custom dataset for intent recognition."""
    def __init__(self, data: List[Tuple[List[int], int]], tokenizer: nn.Module):
        """
        Args:
            data (List[Tuple[List[int], int]]): List of tuples containing tokenized sentence and label.
            tokenizer (nn.Module): Tokenizer model.
        """
        self.data = data
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sentence, label = self.data[idx]
        tensorized_sentence = torch.tensor(sentence, dtype=torch.long)
        return tensorized_sentence, torch.tensor(label, dtype=torch.long)


class MultiHeadAttentionModel(nn.Module):
    """Model with Multi-Head Attention for intent recognition."""
    def __init__(self, vocab_size: int, embedding_dim: int, num_heads: int, num_classes: int):
        """
        Args:
            vocab_size (int): Size of the vocabulary.
            embedding_dim (int): Dimension of the embedding layer.
            num_heads (int): Number of attention heads.
            num_classes (int): Number of output classes.
        """
        super(MultiHeadAttentionModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.attention = nn.MultiheadAttention(embed_dim, num_heads)
        self.fc = nn.Linear(embedding_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_length).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, num_classes).
        """
        embedded = self.embedding(x)
        attn_output, _ = self.attention(embedded, embedded, embedded)
        output = self.fc(attn_output[:, -1, :])  # Get the last hidden state
        return output
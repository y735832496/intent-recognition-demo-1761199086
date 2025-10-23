import json
from data_loader import DataLoader
from model import IntentRecognitionModel
from prediction import PredictionScript
from config import Config

def main():
    config = Config()
    data_loader = DataLoader(config)
    model = IntentRecognitionModel(config)
    model.train(data_loader)
    predictor = PredictionScript(model)
    predictor.predict(data_loader.test_data)

if __name__ == "__main__":
    main()

# data_loader.py
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from config import Config

class DataHandling(Dataset):
    def __init__(self, config: Config):
        self.data = pd.read_csv(config.data_path)
        self.config = config

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data.iloc[idx]

class DataLoader:
    def __init__(self, config: Config):
        self.dataset = DataHandling(config)
        self.loader = DataLoader(self.dataset, batch_size=config.batch_size, shuffle=True)

    def get_data(self):
        return self.loader

# model.py
import torch
import torch.nn as nn
from config import Config

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, num_heads)

    def forward(self, query, key, value):
        attn_output, _ = self.attention(query, key, value)
        return attn_output

class IntentRecognitionModel(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.embedding = nn.Embedding(config.vocab_size, config.embedding_dim)
        self.attention = MultiHeadAttention(config.embedding_dim, config.num_heads)
        self.fc = nn.Linear(config.embedding_dim, config.num_classes)

    def forward(self, x):
        x = self.embedding(x)
        x = self.attention(x, x, x)
        x = x.mean(dim=1)
        x = self.fc(x)
        return x

    def train(self, data_loader):
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self.parameters(), lr=0.001)
        for epoch in range(10):  # assuming 10 epochs
            for data in data_loader:
                optimizer.zero_grad()
                outputs = self(data)
                loss = criterion(outputs, data['labels'])
                loss.backward()
                optimizer.step()

# prediction.py
from model import IntentRecognitionModel

class PredictionScript:
    def __init__(self, model: IntentRecognitionModel):
        self.model = model

    def predict(self, test_data):
        self.model.eval()
        with torch.no_grad():
            predictions = self.model(test_data)
            return torch.argmax(predictions, dim=1)

# config.json
{
    "data_path": "data.csv",
    "batch_size": 32,
    "embedding_dim": 128,
    "num_heads": 8,
    "vocab_size": 10000,
    "num_classes": 10
}
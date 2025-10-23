import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from typing import List, Tuple

class IntentDataset(Dataset):
    """
    Custom dataset for intent recognition.
    """

    def __init__(self, data_file: str, tokenizer: object, max_len: int = 128):
        """
        Args:
            data_file (str): Path to the data file in CSV format.
            tokenizer (object): Tokenizer object for tokenizing text.
            max_len (int): Maximum length of the text sequences.
        """
        self.data = pd.read_csv(data_file)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        text = self.data.iloc[idx]['text']
        intent = self.data.iloc[idx]['intent']
        tokenized_text = self.tokenizer.encode_plus(
            text,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_tensors="pt"
        )
        input_ids = tokenized_text['input_ids'].squeeze(0)
        attention_mask = tokenized_text['attention_mask'].squeeze(0)
        return input_ids, attention_mask, torch.tensor(intent, dtype=torch.long)

class DataLoaderModule:
    """
    Data loader module for handling data during training and prediction.
    """

    def __init__(self, data_file: str, tokenizer: object, batch_size: int = 32, max_len: int = 128):
        """
        Args:
            data_file (str): Path to the data file in CSV format.
            tokenizer (object): Tokenizer object for tokenizing text.
            batch_size (int): Number of samples per batch.
            max_len (int): Maximum length of the text sequences.
        """
        self.data_file = data_file
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.max_len = max_len
        self.dataset = IntentDataset(self.data_file, self.tokenizer, self.max_len)
        self.dataloader = DataLoader(self.dataset, batch_size=self.batch_size, shuffle=True)

    def get_dataloader(self) -> DataLoader:
        """
        Returns the dataloader.
        """
        return self.dataloader
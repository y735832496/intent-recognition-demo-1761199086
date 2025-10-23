import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np

class IntentDataset(Dataset):
    """Custom dataset for intent recognition."""
    
    def __init__(self, data_file: str, tokenizer, max_len: int):
        """
        Args:
            data_file (str): Path to the data file.
            tokenizer: Tokenizer object.
            max_len (int): Maximum length of the sequences.
        """
        self.data = pd.read_csv(data_file)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        """Return the number of data points in the dataset."""
        return len(self.data)

    def __getitem__(self, idx: int):
        """Get a sample from the dataset.

        Args:
            idx (int): Index of the sample.

        Returns:
            tuple: (input_ids, attention_mask, labels)
        """
        text = self.data.iloc[idx]['text']
        label = self.data.iloc[idx]['label']
        
        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            return_tensors='pt',
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].flatten()
        attention_mask = encoding['attention_mask'].flatten()
        labels = torch.tensor(label, dtype=torch.long)
        
        return input_ids, attention_mask, labels

class DataCollator:
    """Collate function for DataLoader."""
    
    def __call__(self, batch):
        """
        Args:
            batch (list): List of samples from the dataset.

        Returns:
            tuple: (input_ids, attention_mask, labels)
        """
        input_ids = torch.stack([item[0] for item in batch])
        attention_mask = torch.stack([item[1] for item in batch])
        labels = torch.stack([item[2] for item in batch])
        return input_ids, attention_mask, labels

def load_data(data_file: str, tokenizer, max_len: int, batch_size: int):
    """Load and prepare the dataset for training.

    Args:
        data_file (str): Path to the data file.
        tokenizer: Tokenizer object.
        max_len (int): Maximum length of the sequences.
        batch_size (int): Batch size for DataLoader.

    Returns:
        DataLoader: DataLoader object.
    """
    dataset = IntentDataset(data_file, tokenizer, max_len)
    data_collator = DataCollator()
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=data_collator)
    return loader
import torch
from torch.utils.data import Dataset
from transformers import BertTokenizer

class TextPairDataset(Dataset):
    def __init__(self, pairs, tokenizer_name="bert-base-uncased", max_length=128):
        self.pairs = pairs
        self.tokenizer = BertTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        text1, text2, label = self.pairs[idx]

        encoding1 = self.tokenizer(
            text1,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )

        encoding2 = self.tokenizer(
            text2,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )

        return {
            "input_ids1": encoding1["input_ids"].squeeze(0),
            "attention_mask1": encoding1["attention_mask"].squeeze(0),
            "input_ids2": encoding2["input_ids"].squeeze(0),
            "attention_mask2": encoding2["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.float32)
        }

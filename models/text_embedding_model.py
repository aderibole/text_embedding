import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel

class TextEmbeddingModel(nn.Module):
    def __init__(self, model_name="bert-base-uncased", output_dim=1536):
        super().__init__()
        
        self.encoder = BertModel.from_pretrained(model_name)
        self.projection = nn.Linear(self.encoder.config.hidden_size, output_dim)

    def forward(self, input_ids, attention_mask):

        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        embeddings = outputs.last_hidden_state.mean(dim=1)
        projected = self.projection(embeddings)
        return F.normalize(projected, p=2, dim=1)

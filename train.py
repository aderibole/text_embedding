import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from configs.config import Config
from models.text_embedding_model import TextEmbeddingModel
from utils.losses import cosine_similarity_loss
from utils.data_loader import load_and_prepare_pairs
from utils.dataset import TextPairDataset


def train():
    
    all_pairs = load_and_prepare_pairs(Config.DATA_PATHS)
    dataset = TextPairDataset(all_pairs, tokenizer_name=Config.MODEL_NAME)

    # Train/validation split
    val_size = int(len(dataset) * Config.VAL_RATIO)
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(Config.SEED)
    )

    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=Config.EVAL_BATCH_SIZE, shuffle=False)

    
    model = TextEmbeddingModel(Config.MODEL_NAME, Config.OUTPUT_DIM).to(Config.DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=Config.LEARNING_RATE)

    # Training loop
    for epoch in range(Config.EPOCHS):
        model.train()
        train_loss = 0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{Config.EPOCHS} - Training"):
            
            input_ids1 = batch["input_ids1"].to(Config.DEVICE)
            attention_mask1 = batch["attention_mask1"].to(Config.DEVICE)
            input_ids2 = batch["input_ids2"].to(Config.DEVICE)
            attention_mask2 = batch["attention_mask2"].to(Config.DEVICE)
            labels = batch["label"].to(Config.DEVICE)

            emb1 = model(input_ids1, attention_mask1)
            emb2 = model(input_ids2, attention_mask2)

            loss = cosine_similarity_loss(emb1, emb2, labels)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)

        # Validation loop
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{Config.EPOCHS} - Validation"):
                input_ids1 = batch["input_ids1"].to(Config.DEVICE)
                attention_mask1 = batch["attention_mask1"].to(Config.DEVICE)
                input_ids2 = batch["input_ids2"].to(Config.DEVICE)
                attention_mask2 = batch["attention_mask2"].to(Config.DEVICE)
                labels = batch["label"].to(Config.DEVICE)

                emb1 = model(input_ids1, attention_mask1)
                emb2 = model(input_ids2, attention_mask2)

                loss = cosine_similarity_loss(emb1, emb2, labels)
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)

        print(f"Epoch {epoch+1}/{Config.EPOCHS} - Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

    # Save model
    torch.save(model.state_dict(), Config.MODEL_SAVE_PATH)
    print(f"Model saved at {Config.MODEL_SAVE_PATH}")


if __name__ == "__main__":
    train()

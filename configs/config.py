import torch
from pathlib import Path

class Config:
    BATCH_SIZE = 16
    EVAL_BATCH_SIZE = 32
    # MAX_LENGTH = 128
    VAL_RATIO = 0.2
    SEED = 42
    MODEL_NAME = "bert-base-uncased"
    OUTPUT_DIM = 1536
    LEARNING_RATE = 1e-5
    EPOCHS = 5
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    DATA_PATHS = {
        "dataset1": "data/customerSurportdataset1.csv",
        "dataset2": "data/customerSurportdataset2.csv",
        "dataset3": "data/customerSurportdataset3.csv"
    }

    MODEL_DIR = Path("models/saved")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_SAVE_PATH = MODEL_DIR / "text_embedding_transformer_model3.pth"

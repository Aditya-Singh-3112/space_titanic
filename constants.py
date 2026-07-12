from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
TRAIN_PATH = BASE_DIR / "data" / "train.csv"
TEST_PATH = BASE_DIR / "data" / "test.csv"

TARGET_COLUMN = "Transported"
FEATURE_COLUMNS = [
    "ShoppingMall",
    "FoodCourt",
    "RoomService",
    "Spa",
    "VRDeck"
]

EPOCHS = 100
BATCH_SIZE = 32


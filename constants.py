from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
TRAIN_PATH = BASE_DIR / "data" / "train.csv"
TEST_PATH = BASE_DIR / "data" / "test.csv"
CLEANED_TRAIN_PATH = BASE_DIR / "data" / "cleaned_train.csv"
CLEANED_TEST_PATH = BASE_DIR / "data" / "cleaned_test.csv"

TARGET_COLUMN = "Transported"
FEATURE_COLUMNS = [
    "ShoppingMall",
    "FoodCourt",
    "RoomService",
    "Spa",
    "VRDeck",
    "Destination",
    "VIP",
    "CryoSleep",
    "Destination"
]

EPOCHS = 100
BATCH_SIZE = 32


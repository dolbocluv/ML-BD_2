import os
import kagglehub

LOCAL_DATASET_PATH = None

if LOCAL_DATASET_PATH and os.path.exists(LOCAL_DATASET_PATH):
    DATASET_PATH = LOCAL_DATASET_PATH
else:
    BASE_PATH = kagglehub.dataset_download("stealthknight/bird-vs-drone")
    DATASET_PATH = os.path.join(BASE_PATH, "Dataset")
    print(f"Dataset downloaded to: {DATASET_PATH}")

REPORTS_DIR = "reports"
os.makedirs(REPORTS_DIR, exist_ok=True)

IMG_SIZE = 224
NUM_CLASSES = 2
BATCH_SIZE = 16
EPOCHS = 3
USE_CLASS_WEIGHT = True
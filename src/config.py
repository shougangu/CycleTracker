import os
from imutils import paths

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
RES_DIR = os.path.join(PROJECT_ROOT, "res")


# --- Data Directories ---
TRAIN_CARD_DATA_DIR = os.path.join(RES_DIR, "newCards")
TEST_CARD_DATA_DIR = os.path.join(RES_DIR, "testCard")

# -- Auto Crop Working Paths ---
AUTOCROP_DIR = os.path.join(RES_DIR, "AutoCrop")
TEMPLATE_IMAGE_PATH = os.path.join(RES_DIR, "MysteryCardLarge.png")
BASE_IMAGE_PATH = os.path.join(RES_DIR, "baseScreenshot.png")
ORIGINAL_IMAGE_PATH = os.path.join(RES_DIR, "testScreenshot.png")
OUTPUT_IMAGE_PATH = os.path.join(AUTOCROP_DIR, "boundingBoxes.png")

# --- Model Variables ---
CARD_MODEL_PATH = os.path.join(RES_DIR, "card_classifier.keras")
CARD_CATEGORIES = 156
IMAGE_WIDTH = 32
IMAGE_HEIGHT = 32
IMAGE_DEPTH = 3

# --- Card to ID correspondance --- #
image_names = sorted(list(paths.list_images(TRAIN_CARD_DATA_DIR))) 
index_to_card = [os.path.splitext(os.path.basename(path))[0] for path in image_names]
card_to_index = {card: index for index, card in enumerate(index_to_card)}

RATIO = 1.23320158103
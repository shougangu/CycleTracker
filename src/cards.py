import numpy as np
import os
import time
import tkinter
from PIL import Image, ImageTk, ImageGrab

# --- TensorFlow / Keras Imports (Updated for TF 2.x) ---
# Note: Keras is now part of TensorFlow.
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.models import load_model

# --- End of TF/Keras Imports ---

# Setting up data
import cv2
import mss
from imutils import paths

# Use other files
from LeNetClass import LeNet
from config import *

# Global variable to cache the loaded model
_cached_model = None

def get_model():
    """
    Get the trained model, loading it only once and caching it.
    
    Returns:
        Trained Keras model for card prediction
    """
    global _cached_model
    if _cached_model is None:
        print("[INFO] Loading model for the first time...")
        _cached_model = load_model(CARD_MODEL_PATH)
        print("[INFO] Model loaded and cached.")
    return _cached_model

    
def load_training_cards(padding_x=0.10, padding_y=0.10, augment_per_image=8):
    """
    Loads images from trainData/ dir with enhanced augmentation for screenshot conditions
    """
    image_names = sorted(list(paths.list_images(TRAIN_CARD_DATA_DIR)))
    
    # Create more samples per image to handle 156 classes better
    total_samples = len(image_names) * augment_per_image
    x_train = np.zeros((total_samples, 32, 32, 3))
    y_train = np.zeros(total_samples)
    
    sample_idx = 0
    
    for i, image_path in enumerate(image_names):
        img = cv2.imread(image_path)
            
        h, w = img.shape[:2]
        
        # Reduced padding to keep more card content (was 0.15, now 0.10)
        start_x = int(w * padding_x)
        end_x = int(w * (1-padding_x))
        start_y = int(h * padding_y)
        end_y = int(h * (1-padding_y))
        
        img = img[start_y:end_y, start_x:end_x]
        img = cv2.resize(img, (32, 32))
        
        # Create multiple augmented versions per image
        for j in range(augment_per_image):
            # Apply screenshot-like transformations
            aug_img = img.copy()
            
            # 1. Add slight blur (common in screenshots)
            if np.random.random() > 0.5:
                blur_size = np.random.choice([1, 3])
                aug_img = cv2.GaussianBlur(aug_img, (blur_size, blur_size), 0)
            
            # 2. Add brightness/contrast variations
            alpha = np.random.uniform(0.8, 1.2)  # contrast
            beta = np.random.randint(-15, 15)    # brightness
            aug_img = cv2.convertScaleAbs(aug_img, alpha=alpha, beta=beta)
            
            # 3. Add slight noise
            if np.random.random() > 0.7:
                noise = np.random.randint(-10, 10, aug_img.shape, dtype=np.int16)
                aug_img = np.clip(aug_img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            
            x_train[sample_idx] = img_to_array(aug_img)
            y_train[sample_idx] = i
            sample_idx += 1
    
    # Trim to actual size
    x_train = x_train[:sample_idx]
    y_train = y_train[:sample_idx]
    
    print(f"[INFO] Generated {sample_idx} training samples from {len(image_names)} images")
    return x_train, y_train

def train_card_model():
    """
    Train model with enhanced data for screenshot conditions
    """
    EPOCHS = 150  # Reduced from 300 to prevent overfitting
    INIT_LR = 5e-4  # Slightly lower learning rate for stability
    BS = 16  # Increased batch size for better gradient estimates

    print("[INFO] Loading Enhanced Images")
    x_train, y_train = load_training_cards()

    # Normalize data
    x_train = x_train.astype('float32') / 255.0
    y_train = to_categorical(y_train, num_classes=CARD_CATEGORIES)

    aug = ImageDataGenerator(
        width_shift_range=0.05,
        height_shift_range=0.05,
        zoom_range=0.05
    )

    print("[INFO] Compiling model...")
    model = LeNet.build(width=32, height=32, depth=3, classes=CARD_CATEGORIES)
    opt = Adam(learning_rate=INIT_LR)  # Removed weight_decay for now
    model.compile(loss="categorical_crossentropy", optimizer=opt, metrics=["accuracy"])

    print("[INFO] Training network...")
    H = model.fit(aug.flow(x_train, y_train, batch_size=BS), 
                  validation_data=(x_train, y_train), steps_per_epoch=len(x_train) // BS,
                  epochs=EPOCHS, verbose=1)

    print("[INFO] Serializing network...")
    model.save(CARD_MODEL_PATH)
    
    # Print final training accuracy
    final_loss, final_acc = model.evaluate(x_train, y_train, verbose=0)
    print(f"[INFO] Final Training Accuracy: {final_acc:.4f}")
    
    return H

def predict_card(screenshot, bounding_box, model):
    """
    Predict the card in the given bounding box from the screenshot.
    screenshot: NumPy array of the screenshot
    bounding_box: (x1, y1, x2, y2) tuple defining the bounding box
    model: Trained Keras model for card prediction
    """
    card_region = screenshot[bounding_box[1]:bounding_box[3], bounding_box[0]:bounding_box[2]]
    img = cv2.resize(card_region, (32, 32)) 
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)
    output = model.predict(img, verbose=0)[0]
    label = output.argmax()
    confidence = output[label]
    card = index_to_card[label]
    print(f"Prediction: {card} ({confidence*100:.1f}%)")
    return card

def predict_cropped_card(cropped_card, model=None, confidence_threshold=0.3):
    """
    Predict the card from a cropped image with enhanced preprocessing.
    
    Args:
        cropped_card: NumPy array of the cropped card image
        model: Trained Keras model (optional, will use cached if None)
        confidence_threshold: Minimum confidence for valid prediction
    
    Returns:
        tuple: card_name
    """
    # Use cached model if none provided
    if model is None:
        model = get_model()
    
    img = cv2.resize(cropped_card, (32, 32))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)
    
    output = model.predict(img, verbose=0)[0]
    label = output.argmax()
    confidence = output[label]
    
    # Check confidence threshold
    if confidence < confidence_threshold:
        return "Low_Confidence", confidence
    
    card = index_to_card[label]
    print(f"Prediction: {card} ({confidence*100:.1f}%)")
    return card
if __name__ == "__main__":
    train_card_model()
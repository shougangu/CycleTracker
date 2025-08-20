# GitHub Copilot Instructions

## Project Overview

This is a **Clash Royale Card Detection and Cycle Tracking** project that uses machine learning to:

-   Detect and classify Clash Royale cards from gameplay screenshots
-   Track opponent's card cycle and elixir count
-   Provide real-time predictions during gameplay

## Technology Stack

-   **Language**: Python 3.10+
-   **ML Framework**: TensorFlow/Keras
-   **Computer Vision**: OpenCV
-   **Image Processing**: PIL, NumPy
-   **GUI**: Tkinter
-   **Screen Capture**: mss, PIL.ImageGrab
-   **Package Management**: uv

## Project Structure

```
├── main.py                 # Entry point
├── pyproject.toml         # Dependencies and project config
├── src/
│   ├── cards.py           # Card detection and training functions
│   ├── segment_cards.py   # Card segmentation and template matching from select screenshot
│   ├── LeNetClass.py      # CNN architecture definition
│   ├── config.py          # Configuration and constants
├── res/
│   ├── newCards/          # Training card images (156 categories)
│   ├── AutoCrop/          # Processed images
│   ├── card_classifier.keras  # Trained model
│   └── *.png              # Template and test images
```

## Key Components

### 1. Card Detection (`cards.py`)

-   **Function**: `load_training_cards()` - Loads and preprocesses training images
-   **Function**: `train_card_model()` - Trains LeNet CNN with data augmentation
-   **Function**: `predict_card()` - Predicts card from screenshot region
-   **Model**: LeNet CNN with 32x32 input, 156 output classes
-   **Augmentation**: Width/height shifts, zoom, brightness variation

### 2. Card Segmentation (`segment_cards.py`)

-   **Function**: `find_mystery_cards_and_extract()` - Template matching to find card positions
-   **Function**: `extract_individual_cards()` - Crops individual cards from screenshots
-   **Template Matching**: Uses MysteryCard.png template with multiple scales
-   **Filtering**: Removes overlapping detections, finds card sequences

### 3. Model Architecture (`LeNetClass.py`)

-   **Architecture**: LeNet CNN
-   **Layers**: Conv2D → ReLU → MaxPool → Conv2D → Dropout → ReLU → MaxPool → Dense → Dropout → Dense
-   **Input**: 32x32x3 RGB images
-   **Output**: 156 classes (one per card type)
-   **Regularization**: Dropout layers (0.2) to prevent overfitting

## Coding Guidelines

### Data Handling

-   Always normalize pixel values by dividing by 255
-   Apply data augmentation for robustness
-   Handle image preprocessing consistently (resize to 32x32)

### Image Processing

-   Use OpenCV for image operations (BGR format)
-   Convert to RGB when using PIL
-   Apply padding/cropping to focus on card content
-   Resize consistently to model input size

### Real-time Detection

-   Use template matching for initial card localization
-   Apply trained CNN for card classification
-   Implement confidence thresholds for predictions
-   Handle edge cases (partial cards, occlusion)

### Current Goals
-   Elixir tracker: First crop the time left of the game and OCR to get a value (this is to determine the initial elixir). Then add a real-time elixir tracker that updates as the game progresses. Elixir is lost when a card is played, and gained over time
-   Improve the model accuracy when determining the identity of a cropped card
-   Determine a method to deploy this as a web application with possible backend and cloud deployment options 
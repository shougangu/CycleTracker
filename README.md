# Clash Royale Card Cycle Tracker

AI-powered opponent card cycle tracking for Clash Royale with computer vision and machine learning.

## Features

- **Real-time Card Detection**: Identifies all 156 Clash Royale cards from gameplay screenshots
- **Opponent Cycle Tracking**: Maintains 8-card cycle deque to predict upcoming cards
- **Game Timer OCR**: Extracts match information using optimized Tesseract configuration
- **Elixir Tracking**: Monitors opponent elixir count based on card plays and time
- **Template Matching**: Locates card positions using multi-scale template detection

## Next Steps

- [ ] Integrate TimeTracker with CardTracker to support elixir counting (current task - 3 hours)
- [ ] Evolution card tracking (1 hour)
- [ ] Web application deployment (5 hours)
- [ ] Create more robust Detection + Classification workflow which allow for more robust segmentation outside of spectator view (in the distant future)

## Tech Stack

- **Python 3.10+** with uv package management
- **TensorFlow/Keras** - LeNet CNN for card classification (156 classes)
- **OpenCV** - Image processing and template matching
- **PyTesseract** - OCR for game timer extraction
- **PIL/mss** - Screenshot capture and image handling

## Quick Start

```bash
# Install dependencies
uv sync

# Run card detection
uv run python src/segment_cards.py

# Test cycle tracking
uv run python src/classes.py
```

## Project Structure

```
src/
├── cards.py          # ML model training & prediction
├── segment_cards.py  # Card detection & OCR
├── classes.py        # Card & CardTracker classes
├── LeNetClass.py     # CNN architecture
└── config.py         # Configuration constants

res/
├── newCards/         # Training images (156 card types)
├── card_classifier.keras  # Trained model
└── *.png            # Test images & templates
```

## Core Components

### Card Detection
- LeNet CNN trained on 1,248 augmented samples
- Template matching for card positioning
- 32x32 input with 156 output classes

### Cycle Tracking
- Deque-based opponent hand simulation
- Change detection using SSIM
- Confidence-based card prediction

### OCR System
- Specialized preprocessing for white bolded game text
- Multiple PSM modes for robust timer extraction
- Character whitelist optimization

## Model Performance

- **Training**: Enhanced data augmentation (8x samples per card)
- **Accuracy**: Optimized for screenshot conditions vs clean card images
- **Speed**: Real-time detection with template matching acceleration

## Usage

```python
from classes import CardTracker

# Initialize tracker
tracker = CardTracker()

# Process gameplay screenshot
cards = tracker.detect_cards(screenshot)
opponent_cycle = tracker.get_predicted_cycle()
elixir_count = tracker.get_elixir_estimate()
```


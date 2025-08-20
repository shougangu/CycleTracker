# Clash Royale Opponent Card Cycle Tracking - Implementation Guide
To do:
    - elixir tracker
        - crop the time left (done)
        - add elixir attributes to CardTracker (current)
    - placed_number and evo tracker for each card
    - improve model accuracy (done)
    - inetgrate with JS/HTML (next)
## Overview

Track opponent's 8-card cycle in real-time by detecting card placements and maintaining a deque representing their hand and upcoming cards.

## Step-by-Step Implementation Guide

### Phase 0: Game State Detection

#### Step 0.1: Time Segmentation System

Accurately extract the remaining game time for elixir calculations and game state tracking.

##### Time Display Location & Characteristics

-   **Position**: Top-center of screen, typically around coordinates (screen_width/2, 50-80px from top)
-   **Format**: "M:SS" (e.g., "2:30", "1:45", "0:15")
-   **Visual Properties**:
    -   White/light colored text on dark background
    -   Consistent font size across different screen resolutions
    -   May have slight shadow or outline for visibility

##### Step 0.1.1: Define Time Region Detection

```python
def get_time_region_coordinates(screenshot_width, screenshot_height):
    """
    Calculate the bounding box for game timer based on screen resolution.

    Args:
        screenshot_width (int): Width of the game screenshot
        screenshot_height (int): Height of the game screenshot

    Returns:
        Tuple[int, int, int, int]: (x1, y1, x2, y2) coordinates for time region
    """
    # Time is typically in top 10% of screen, centered horizontally
    center_x = screenshot_width // 2
    time_width = int(screenshot_width * 0.15)  # ~15% of screen width
    time_height = int(screenshot_height * 0.08)  # ~8% of screen height

    x1 = center_x - time_width // 2
    x2 = center_x + time_width // 2
    y1 = int(screenshot_height * 0.02)  # 2% from top
    y2 = y1 + time_height

    return (x1, y1, x2, y2)
```

##### Step 0.1.2: Implement Time Text Extraction

```python
def extract_game_time(screenshot, time_coords):
    """
    Extract game time using OCR from the specified region.

    Args:
        screenshot (np.ndarray): Full game screenshot
        time_coords (Tuple[int, int, int, int]): Time region coordinates

    Returns:
        Tuple[int, int]: (minutes, seconds) or (-1, -1) if extraction failed
    """
    x1, y1, x2, y2 = time_coords
    time_region = screenshot[y1:y2, x1:x2]

    # Preprocessing for better OCR accuracy
    # 1. Convert to grayscale
    gray = cv2.cvtColor(time_region, cv2.COLOR_BGR2GRAY)

    # 2. Apply threshold to isolate white text
    _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)

    # 3. Resize for better OCR (upscale small text)
    scale_factor = 3
    resized = cv2.resize(binary, None, fx=scale_factor, fy=scale_factor,
                        interpolation=cv2.INTER_CUBIC)

    # 4. Apply morphological operations to clean up text
    kernel = np.ones((2,2), np.uint8)
    cleaned = cv2.morphologyEx(resized, cv2.MORPH_CLOSE, kernel)

    return cleaned, parse_time_from_image(cleaned)
```

##### Step 0.1.3: Time Parsing & Validation

```python
def parse_time_from_image(processed_image):
    """
    Use OCR to extract time string and parse into minutes/seconds.

    Args:
        processed_image (np.ndarray): Preprocessed binary image

    Returns:
        Tuple[int, int]: (minutes, seconds) or (-1, -1) if parsing failed
    """
    import pytesseract

    # Configure OCR for digits and colon only
    custom_config = r'--oem 3 --psm 8 -c tessedit_char_whitelist=0123456789:'

    try:
        # Extract text from image
        time_text = pytesseract.image_to_string(processed_image, config=custom_config)
        time_text = time_text.strip().replace(' ', '')

        # Validate format (M:SS or MM:SS)
        if ':' not in time_text:
            return (-1, -1)

        parts = time_text.split(':')
        if len(parts) != 2:
            return (-1, -1)

        minutes = int(parts[0])
        seconds = int(parts[1])

        # Validate reasonable time bounds (0:00 to 6:00 for overtime)
        if minutes < 0 or minutes > 6 or seconds < 0 or seconds > 59:
            return (-1, -1)

        return (minutes, seconds)

    except (ValueError, Exception) as e:
        print(f"[ERROR] Time parsing failed: {e}")
        return (-1, -1)
```

##### Step 0.1.4: Alternative Pattern-Based Time Detection

For scenarios where OCR is unreliable, implement template matching:

```python
def detect_time_by_pattern(screenshot, time_coords):
    """
    Alternative time detection using digit template matching.

    Args:
        screenshot (np.ndarray): Full game screenshot
        time_coords (Tuple[int, int, int, int]): Time region coordinates

    Returns:
        Tuple[int, int]: (minutes, seconds) or (-1, -1) if detection failed
    """
    x1, y1, x2, y2 = time_coords
    time_region = screenshot[y1:y2, x1:x2]

    # Load pre-saved digit templates (0-9 and ':')
    digit_templates = load_digit_templates()

    # Convert to grayscale and threshold
    gray = cv2.cvtColor(time_region, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)

    # Find digit locations using template matching
    detected_chars = []

    for char, template in digit_templates.items():
        result = cv2.matchTemplate(binary, template, cv2.TM_CCOEFF_NORMED)
        locations = np.where(result >= 0.8)

        for pt in zip(*locations[::-1]):
            detected_chars.append((pt[0], char))  # (x_position, character)

    # Sort by x-position and reconstruct time string
    detected_chars.sort(key=lambda x: x[0])
    time_string = ''.join([char for _, char in detected_chars])

    return parse_time_string(time_string)
```

##### Step 0.1.5: Time Tracking Integration

```python
class GameTimeTracker:
    """Track game time and calculate elixir implications."""

    def __init__(self, screenshot_width, screenshot_height):
        self.time_coords = get_time_region_coordinates(screenshot_width, screenshot_height)
        self.current_minutes = -1
        self.current_seconds = -1
        self.last_valid_time = None
        self.time_history = []

    def update_time(self, screenshot):
        """Update current game time from screenshot."""
        minutes, seconds = extract_game_time(screenshot, self.time_coords)

        if minutes != -1 and seconds != -1:
            self.current_minutes = minutes
            self.current_seconds = seconds
            self.last_valid_time = (minutes, seconds)
            self.time_history.append((time.time(), minutes, seconds))
            return True
        return False

    def get_initial_elixir(self):
        """Calculate initial elixir based on current game time."""
        if self.current_minutes == -1:
            return 5  # Default starting elixir

        total_seconds = self.current_minutes * 60 + self.current_seconds

        # Standard match is 3:00 (180 seconds)
        if total_seconds >= 180:
            return 5  # Match start
        elif total_seconds >= 60:
            return min(10, 5 + (180 - total_seconds) // 18)  # Mid-game
        else:
            return 10  # Late game (double elixir)

    def is_double_elixir_time(self):
        """Check if currently in double elixir period (last minute)."""
        return self.current_minutes == 0 or (self.current_minutes == 1 and self.current_seconds == 0)
```

##### Step 0.1.6: Integration with Main System

Add time tracking to the CardTracker initialization:

```python
def initialize_cards(self, screenshot: np.ndarray) -> bool:
    """Enhanced initialization with time tracking."""
    # Initialize time tracker
    h, w = screenshot.shape[:2]
    self.time_tracker = GameTimeTracker(w, h)

    # Update initial time
    if self.time_tracker.update_time(screenshot):
        initial_elixir = self.time_tracker.get_initial_elixir()
        print(f"[INFO] Game time detected: {self.time_tracker.current_minutes}:{self.time_tracker.current_seconds:02d}")
        print(f"[INFO] Estimated initial elixir: {initial_elixir}")

    # Continue with existing card detection...
    # [rest of existing initialization code]
```

### Phase 1: Core Infrastructure Setup

#### Step 1.1: Create Card Class

-   Define Card class with attributes:
    -   `identity` (starts as "MysteryCard")
    -   `last_image` (for change detection)
    -   `position_index` (0-7 in card layout)
    -   `is_identified` (boolean flag)
    -   `placement_cooldown` (prevent double detection)

#### Step 1.2: Initialize Detection System

-   Use `find_mystery_cards_and_extract()` to get 8 bounding boxes
-   Create 8 Card objects, one for each position
-   Store bounding boxes for continuous monitoring
-   Initialize deque with the 8 Card objects

#### Step 1.3: Capture Initial State

-   Take screenshot and extract card regions using bounding boxes
-   Store initial images in each Card's `last_image` attribute
-   All cards start as "MysteryCard" identity

### Phase 2: Change Detection Implementation

#### Step 2.1: Build Change Detection Algorithm

-   Compare current frame vs stored `last_image` for each card position
-   Use structural similarity (SSIM) or pixel difference methods
-   Set threshold for detecting placement animation (recommend 0.15)
-   Return boolean indicating if card placement detected

#### Step 2.2: Create Main Detection Loop

-   Continuously capture screenshots at target FPS (10-15 recommended)
-   For each card position, extract current card region
-   Run change detection between current and last stored image
-   Update `last_image` after each check

#### Step 2.3: Add Placement Cooldown System

-   After detecting placement, set cooldown period (30-60 frames)
-   Prevent re-detecting same placement during animation
-   Decrement cooldown each frame until reaching zero

### Phase 3: Card Identification Integration

#### Step 3.1: Implement Card Identification Logic

-   When placement detected and card not yet identified:
    -   Use `predict_card()` function on the card region
    -   Only accept predictions above confidence threshold (0.8+)
    -   Update Card's `identity` and `is_identified` status

#### Step 3.2: Handle Identification Edge Cases

-   Low confidence predictions remain as "MysteryCard"
-   Store confidence scores for analysis
-   Allow re-identification if consistently getting different results

### Phase 4: Cycle Management System

#### Step 4.1: Implement Card Rotation Logic

-   When card placement confirmed:
    -   Remove placed card from current position in deque
    -   Append same card to end of deque (back of cycle)
    -   Maintain card identity through the rotation

#### Step 4.2: Create Hand State Functions

-   `get_current_hand()`: Return first 4 cards in deque
-   `get_next_cards()`: Return last 4 cards in deque
-   `predict_next_card()`: Return card at index 4 (next to enter hand)

#### Step 4.3: Add Cycle State Tracking

-   Track current hand composition
-   Monitor upcoming cards in queue
-   Log placement history for analysis

### Phase 5: Error Handling & Robustness

#### Step 5.1: Handle Detection Failures

-   If `find_mystery_cards_and_extract()` fails, use last known boxes
-   Implement fallback detection with relaxed parameters
-   Add manual override capabilities for testing

#### Step 5.2: Manage Rapid Multiple Placements

-   Create placement buffer for quick successive detections
-   Process placements in order with timing validation
-   Prevent cycle corruption from simultaneous detections

#### Step 5.3: Add Data Validation

-   Verify card regions have sufficient visibility (not occluded)
-   Validate cycle integrity (8 cards total, no duplicates)
-   Implement recovery mechanisms for corrupted state

### Phase 6: Performance Optimization

#### Step 6.1: Frame Rate Management

-   Target 10-15 FPS for good balance of speed vs accuracy
-   Implement timing controls to prevent excessive CPU usage
-   Add frame skipping during low-activity periods

#### Step 6.2: Memory Management

-   Limit stored image history to prevent memory bloat
-   Clean up old confidence data periodically
-   Optimize image storage format and size

#### Step 6.3: Processing Optimization

-   Resize card regions for faster processing
-   Use efficient comparison algorithms
-   Batch process multiple cards when possible

### Phase 7: Advanced Features (Future)

#### Step 7.1: Elixir Tracking System

-   Create ElixirTracker class with current elixir count
-   Map each card to its elixir cost
-   Calculate elixir changes based on placements and regeneration

#### Step 7.2: Pattern Analysis

-   Track opponent's card usage patterns
-   Analyze cycle speed and preferences
-   Predict likely next plays based on hand state

#### Step 7.3: UI Integration

-   Real-time display of opponent's hand
-   Visual cycle prediction interface
-   Elixir count and regeneration display

## Implementation Testing Strategy

### Unit Testing

1. Test Card class initialization and state management
2. Validate change detection with known placement sequences
3. Test cycle rotation logic with various placement patterns
4. Verify identification accuracy with sample card images

### Integration Testing

1. Test full system with recorded gameplay videos
2. Validate detection accuracy across different game scenarios
3. Test error recovery with intentionally corrupted states
4. Measure performance under various system loads

### Performance Validation

-   Detection latency should be < 100ms per frame
-   Memory usage should remain stable over extended periods
-   Accuracy should exceed 90% for card identification
-   False positive rate should be < 5% for placement detection

## Key Success Metrics

### Accuracy Targets

-   **Card Identification**: >90% accuracy on first placement
-   **Placement Detection**: >95% detection rate, <5% false positives
-   **Cycle Tracking**: >98% accuracy in maintaining correct card order
-   **Real-time Performance**: <100ms processing time per frame

### Robustness Requirements

-   Handle 30+ minutes of continuous gameplay
-   Recover from temporary detection failures
-   Maintain accuracy across different screen resolutions
-   Work with various gameplay speeds and scenarios

This implementation approach provides a robust foundation for accurate opponent card cycle tracking while being modular enough to add advanced features incrementally.

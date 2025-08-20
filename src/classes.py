import numpy as np
from tensorflow.keras.models import load_model

import cv2
import mss
import time
import pytesseract
from collections import deque
from typing import Optional, List, Tuple

from skimage.metrics import structural_similarity as ssim
from cards import predict_cropped_card, get_model
from segment_cards import find_mystery_cards_and_extract, visualize_matches
from config import *

class Timer:
    def __init__(self, card_bounding_boxes: Tuple[int, int, int, int], image: np.ndarray):
        self.card_bounding_boxes = card_bounding_boxes
        self.timer_bounding_box = self.bounding_boxes_to_timer_box(card_bounding_boxes)
        self.timer_image = image[self.timer_bounding_box[1]:min(self.timer_bounding_box[3], image.shape[0]), 
                                 self.timer_bounding_box[0]:min(self.timer_bounding_box[2], image.shape[1])].copy()

    def bounding_boxes_to_timer_box(self, card_bounding_boxes):
        bb = self.card_bounding_boxes
        x1, x2 = (bb[-2][0] + bb[-2][2]) / 2, (bb[-1][0] + bb[-1][2]) / 2
        dx = x2 - x1
        x2 += dx
        y1 = bb[-1][3]
        y2 = y1 + 3 * (dx * RATIO)
        return (int(x1), int(y1), int(x2), int(y2))

    def parse_time_from_image(self):
        cr_config = r'--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789:'
        try:
            time_text = pytesseract.image_to_string(self.timer_image, config=cr_config)
            return time_text
        except (ValueError, Exception) as e:
            print(f"[ERROR] Time parsing failed: {e}")
            return -1
        

class Card:
    def __init__(self, relative_position: int, bounding_box: Tuple[int, int, int, int], new_image: np.ndarray):
        """
        Initialize a card object for tracking individual cards in the opponent's cycle.
        
        Args:
            relative_position (int): The card's position in the 8-card cycle (0-7)
            bounding_box (Tuple[int, int, int, int]): Card's screen coordinates as (x1, y1, x2, y2)
            new_image (np.ndarray): Initial screenshot containing the card
        """
        self.relative_position: int = relative_position
        self.card_identity: str = "Mystery"

        self.frame_to_identify = 5

        self.bounding_box: Tuple[int, int, int, int] = bounding_box
        self.current_cropped_image: np.ndarray = self.crop_new_image(new_image)

        self.model = None
    
    def set_model(self, model):
        """
        Set the cached TensorFlow model to avoid reloading for each prediction.
        
        Args:
            model: Pre-loaded TensorFlow/Keras model for card classification
        """
        self.model = model
    
    def crop_new_image(self, new_image: np.ndarray) -> np.ndarray:
        """
        Crop the new image based on the card's bounding box coordinates.
        
        Args:
            new_image (np.ndarray): Full screenshot image in BGR format
        
        Returns:
            np.ndarray: Cropped image containing only the card region
        """
        x1, y1, x2, y2 = self.bounding_box
        return new_image[y1:y2, x1:x2]
    
    def is_placed(self, new_cropped_image: np.ndarray, threshold: float = 0.5) -> bool:
        """
        Determine if a card has been placed by comparing structural similarity.
        
        Args:
            new_cropped_image (np.ndarray): New cropped card image to compare
            threshold (float, optional): Change detection threshold (0.0-1.0). 
                                       Higher values = more sensitive. Defaults to 0.5.
        
        Returns:
            bool: True if card placement detected (significant change), False otherwise
        """
        current_gray = cv2.cvtColor(self.current_cropped_image, cv2.COLOR_BGR2GRAY)
        new_gray = cv2.cvtColor(new_cropped_image, cv2.COLOR_BGR2GRAY)

        similarity = ssim(current_gray, new_gray)
        placement_detected = similarity < (1 - threshold)

        return placement_detected


    def update_card(self, new_image: np.ndarray, initalise: bool = False) -> bool:
        """
        Update the card's state and detect if it has been placed.
        
        Args:
            new_image (np.ndarray): New full screenshot image
            initalise (bool, optional): Force initialization mode. Defaults to False.
        
        Returns:
            bool: True if card placement was detected, False otherwise
        """
        new_cropped_image = self.crop_new_image(new_image)
        placement_detected = self.is_placed(new_cropped_image)
        self.current_cropped_image = new_cropped_image.copy()

        if self.card_identity == "Mystery_to_be_identified":
            self.frame_to_identify -= 1
            if self.frame_to_identify <= 0:
                self.card_identity = predict_cropped_card(new_cropped_image, self.model)
            return False
        elif placement_detected or initalise:
            if self.card_identity == "Mystery":
                self.card_identity = "Mystery_to_be_identified"
            return True
        else: 
            return False

class CardTracker:
    """
    Main script for tracking opponent's 8-card cycle.
    """
    
    def __init__(self):
        """
        Initialize the CardTracker for monitoring opponent's 8-card cycle.
        
        Sets up empty card lists, cycle queue, detection timing, and model cache.
        """
        self.cards: List[Card] = []
        self.card_cycle: deque = deque()
        self.bounding_boxes: List[Tuple[int, int, int, int]] = []
        self.last_detection_time = 0
        self.detection_interval = 0.5
        self.model = None  # Cache the model to prevent retracing
        
    def initialize_cards(self, screenshot: np.ndarray) -> bool:
        """
        Detect and initialize all 8 cards from a screenshot using template matching.
        
        Args:
            screenshot (np.ndarray): Full screenshot image in BGR format
        
        Returns:
            bool: True if exactly 8 cards were found and initialized, False otherwise
        """
        print("[INFO] Detecting card positions...")
        if self.model is None:
            self.model = get_model()
        
        self.bounding_boxes = find_mystery_cards_and_extract(screenshot)
        
        if not self.bounding_boxes or len(self.bounding_boxes) != 8:
            print(f"[ERROR] Expected 8 cards, found {len(self.bounding_boxes) if self.bounding_boxes else 0}")
            return False
        

        print(f"[INFO] Found {len(self.bounding_boxes)} card positions at {self.bounding_boxes}")
        
        self.cards = []
        for i, bbox in enumerate(self.bounding_boxes):
            card = Card(
                relative_position=i,
                bounding_box=bbox,
                new_image=screenshot
            )
            # Pass the cached model to the card for efficient predictions
            card.set_model(self.model)
            self.cards.append(card)
            
        self.card_cycle = deque(self.cards)
        
        print("[INFO] Card initialization complete!")
        return True
    
    def update_all_cards(self, screenshot: np.ndarray) -> List[int]:
        """
        Update all 8 cards and return indices of cards that were placed.
        
        Args:
            screenshot: Current screenshot
            
        Returns:
            List[int]: Indices of cards that were detected as placed
        """
        placed_cards = []
        
        for i, card in enumerate(self.cards):
            try:
                placement_detected = card.update_card(screenshot)
                if placement_detected:
                    placed_cards.append(i)
                    print(f"[PLACEMENT] Card {i} {card.card_identity} was placed!")
                    self.move_card_to_back(card)
                    
            except Exception as e:
                print(f"[ERROR] Error updating card {i}: {e}")
        
        return placed_cards
    
    def move_card_to_back(self, placed_card: Card) -> None:
        """
        Move a placed card to the back of the cycle queue.
        
        Args:
            placed_card (Card): The card object that was just placed
        """
        try:
            self.card_cycle.remove(placed_card)
            self.card_cycle.append(placed_card)
            print(f"[CYCLE] Card {placed_card.relative_position} moved to back. ")
        except ValueError:
            print(f"[ERROR] Card not found in cycle queue")
    
    def get_current_hand_names(self) -> List[str]:
        """
        Get the names of the cards currently in the opponent's hand (first 4 in cycle).
        
        Returns:
            List[str]: List of card names for positions 0-3 in the cycle
        """
        return [card.card_identity for card in list(self.card_cycle)[:4]]
    
    def get_upcoming_cards(self) -> List[str]:
        """
        Get the names of cards in the queue (not currently in hand).
        
        Returns:
            List[str]: List of card names for positions 4-7 in the cycle
        """
        return [card.card_identity for card in list(self.card_cycle)[4:]]
    
    def print_cycle_state(self) -> None:
        """
        Print the current state of the card cycle for debugging and monitoring.
        
        Displays all 8 cards in their current cycle order.
        """
        print(f"Hand: {[card.card_identity for card in list(self.card_cycle)]}")
        #print(f"Hand (positions 0-3): {self.get_current_hand_names()}")
        #print(f"Queue (positions 4-7): {self.get_upcoming_cards()}")
    
    def run_continuous_tracking(self, source: str = "screenshot") -> None:
        """
        Run continuous card tracking from live screen capture or video file.
        
        Args:
            source (str): Either "screenshot" for live screen capture, 
                         or file path to video for offline analysis
        """
        print("[INFO] Starting continuous card tracking...")
        
        if source == "screenshot":
            with mss.mss() as sct:
                monitor = sct.monitors[1]  # Primary monitor
                
                initial_screenshot = np.array(sct.grab(monitor))
                initial_screenshot = cv2.cvtColor(initial_screenshot, cv2.COLOR_BGRA2BGR)
                
                while not self.initialize_cards(initial_screenshot):
                    print("[ERROR] Failed to initialize cards")
                    initial_screenshot = np.array(sct.grab(monitor))
                    initial_screenshot = cv2.cvtColor(initial_screenshot, cv2.COLOR_BGRA2BGR)

                
                print("[INFO] Press 'q' to quit, 's' to show cycle state")
                
                while True:
                    current_time = time.time()
                    
                    # Limit to target FPS
                    if current_time - self.last_detection_time >= self.detection_interval:
                        screenshot = np.array(sct.grab(monitor))
                        screenshot = cv2.cvtColor(screenshot, cv2.COLOR_BGRA2BGR)
                        placed_cards = self.update_all_cards(screenshot)
                        self.print_cycle_state()
                        
                        self.last_detection_time = current_time
                    
                    time.sleep(0.01)  # Small sleep to prevent 100% CPU
        
        else:
            # Video file mode
            cap = cv2.VideoCapture(source)
            
            # Initialize with first frame
            ret, initial_frame = cap.read()
            if not ret:
                print("[ERROR] Could not read from video source")
                return
            
            if not self.initialize_cards(initial_frame):
                print("[ERROR] Failed to initialize cards")
                return
            
            frame_count = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Process every nth frame based on detection interval
                if frame_count % int(1/self.detection_interval) == 0:
                    placed_cards = self.update_all_cards(frame)
                    
                    if placed_cards:
                        self.print_cycle_state()
                
                # Display frame (optional)
                cv2.imshow('Card Tracking', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            cap.release()
            cv2.destroyAllWindows()

if __name__ == "__main__":
    #tracker = CardTracker()
    #tracker.run_continuous_tracking("screenshot")
    base_screenshot = cv2.imread(BASE_IMAGE_PATH)
    bb = find_mystery_cards_and_extract(base_screenshot)
    timer = Timer(bb, base_screenshot)
    print(timer.parse_time_from_image())
    visualize_matches(base_screenshot, [timer.timer_bounding_box])
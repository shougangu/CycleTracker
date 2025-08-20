import cv2
import numpy as np
import os
from PIL import Image, ImageGrab
import time
from config import *
import pytesseract
from cards import predict_card
from tensorflow.keras.models import load_model


CARD_WIDTH_RATIO = 0.95
def find_mystery_cards_and_extract(screenshot):
    """
    Uses template matching to find 8 MysteryCard.png locations in the screenshot,
    then extracts the card bar and individual cards.
    """
    template = cv2.imread(TEMPLATE_IMAGE_PATH)
    widths_to_test = [100, 80, 140, 60, 40, 20]
    threshold = 0.5
    for width in widths_to_test:
        height = int(width * RATIO)
        matches = remove_overlapping_matches(get_matches(screenshot, template, width, height, threshold))
        centres = boxes_to_centres(matches)
        final_centres = find_card_sequence(centres)
        if final_centres:
            final_boxes = centres_to_boxes(final_centres)
            print(f"[INFO] Found boxes with width {width}")
            return final_boxes
    return False
def get_matches(screenshot, template, width, height, threshold=0.4):
    """
    Perform template matching to find all matches of the template in the screenshot.
    Returns a list of bounding boxes for each match.
    """
    screenshot_gray = cv2.cvtColor(screenshot, cv2.COLOR_BGR2GRAY)
    # Resize template if width and height are provided
    template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    template_gray = cv2.resize(template_gray, (width, height))

    result = cv2.matchTemplate(screenshot_gray, template_gray, cv2.TM_CCOEFF_NORMED)
    locations = np.where(result >= threshold)

    matches = []
    for pt in zip(*locations[::-1]):  # Switch x and y coordinates
        matches.append((pt[0], pt[1], pt[0] + width, pt[1] + height, result[pt[1], pt[0]]))

    sorted_matches = sorted(matches, key=lambda x: x[4], reverse=True)
    sorted_matches = [(x[0], x[1], x[2], x[3]) for x in sorted_matches]

    return sorted_matches
def remove_overlapping_matches(matches):
    """
    Remove overlapping card detections by ensuring minimum distance between centers.
    """
    if not matches:
        return []
    
    first_match = matches[0]
    card_width = first_match[2] - first_match[0]
    card_height = first_match[3] - first_match[1]

    min_distance_x = int(card_width * 0.5)  
    min_distance_y = int(card_height * 0.5)  
    filtered_matches = []
    
    for match in matches:
        x1, y1, x2, y2 = match
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2
        
        too_close = False
        for existing_match in filtered_matches:
            ex1, ey1, ex2, ey2 = existing_match
            existing_center_x = (ex1 + ex2) // 2
            existing_center_y = (ey1 + ey2) // 2
            
            # Check both X and Y distances separately
            distance_x = abs(center_x - existing_center_x)
            distance_y = abs(center_y - existing_center_y)
            
            # Cards are too close if BOTH distances are below thresholds
            if distance_x < min_distance_x and distance_y < min_distance_y:
                too_close = True
                break
        
        if not too_close:
            filtered_matches.append(match)
    
    return filtered_matches
def boxes_to_centres(matches):
    """
    Extract center points from a list of bounding boxes.
    """
    centers = []
    for x1, y1, x2, y2 in matches:
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2
        centers.append((int(center_x), int(center_y)))
    return centers
def find_card_sequence(coordinates, y_tolerance=10, x_diff_tolerance=10):
    if len(coordinates) < 8:
        return None
    coordinates = sorted(coordinates, key=lambda x: x[1], reverse=False)
    for i in range(len(coordinates)):
        for j in range(i+8,i+4,-1):
            if j > len(coordinates): continue
            seq = sorted(coordinates[i:j], key=lambda x: x[0])
            max_y = max(y for _, y in seq)
            min_y = min(y for _, y in seq)
            differences = [abs(seq[k][0] - seq[k + 1][0]) for k in range(len(seq) - 1)]
            if (max_y - min_y <= y_tolerance and max(differences) - min(differences) <= x_diff_tolerance):
                avg_y = int(sum(y for _, y in seq) / len(seq))
                avg_diff = int(sum(differences) / len(differences))
                for _ in range(8-(j-i)):
                    seq.insert(0, (seq[0][0] - avg_diff, avg_y))
                return seq
    return None
def centres_to_boxes(centers, card_width_ratio = CARD_WIDTH_RATIO, ratio=RATIO-0.1):
    """
    Convert a list of center points back to bounding boxes.
    """
    if len(centers) < 2: raise ValueError("At least two centers are required to form bounding boxes.")
    boxes = []
    dx = abs(centers[0][0] - centers[1][0]) * card_width_ratio
    dy = dx * ratio
    for x,y in centers:
        x1 = int(x - dx/2)  # Assuming each card is 32 pixels wide
        x2 = x1 + dx
        y1 = y - dy//2  # Assuming each card is 32 pixels tall
        y2 = y + dy//2
        boxes.append((int(x1), int(y1), int(x2), int(y2)))
    return boxes
def extract_individual_cards(screenshot, card_group):
    """
    Extract individual cards from the card bar.
    """
    for i, match in enumerate(card_group):
        x1, y1, x2, y2 = match
        card = screenshot[y1:y2, x1:x2]
        card_resized = cv2.resize(card, (32, 32))
        output_path = os.path.join(AUTOCROP_DIR, f"card_{i+1}.png")
        cv2.imwrite(output_path, card_resized)
def visualize_matches(screenshot, matches, output_path=OUTPUT_IMAGE_PATH):
        """
        Create a visualization of matched card positions with center points.
        
        Args:
            screenshot: The original screenshot image
            matches: List of bounding boxes in format (x1, y1, x2, y2)
            output_path: Path to save the visualization image
        """
        visual_output = screenshot.copy()
        for idx, (x1, y1, x2, y2) in enumerate(matches):
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            cv2.circle(visual_output, (center_x, center_y), radius=5, color=(0, 255, 0), thickness=-1)  # -1 means filled circle

            cv2.rectangle(visual_output, (x1, y1), (x2, y2), color=(0, 255, 0), thickness=2)  

        cv2.imwrite(output_path, visual_output)
        return visual_output


if __name__ == "__main__":
    model = load_model(CARD_MODEL_PATH)
    base_screenshot = cv2.imread(BASE_IMAGE_PATH)
    screenshot = cv2.imread(ORIGINAL_IMAGE_PATH)
    bb = find_mystery_cards_and_extract(base_screenshot)
    visualize_matches(screenshot, bb)
    extract_individual_cards(screenshot, bb)
    output = [predict_card(screenshot, match, model) for match in bb]
    print(output)

from classes import CardTracker


from config import *



def main():
    tracker = CardTracker()
    
    # Option 1: Live screen capture
    tracker.run_continuous_tracking("screenshot")
    
    # # Option 2: From test image (for testing)
    # test_screenshot = cv2.imread(ORIGINAL_IMAGE_PATH)
    # if test_screenshot is not None:
    #     if tracker.initialize_cards(test_screenshot):
    #         print("[INFO] Test initialization successful!")
    #         tracker.print_cycle_state()
            
    #         # Simulate a few updates
    #         for i in range(3):
    #             placed_cards = tracker.update_all_cards(test_screenshot)
    #             if placed_cards:
    #                 print(f"Detected placements in cards: {placed_cards}")
    #     else:
    #         print("[ERROR] Test initialization failed")
    # else:
    #     print(f"[ERROR] Could not load test image: {ORIGINAL_IMAGE_PATH}")

if __name__ == "__main__":
    main()

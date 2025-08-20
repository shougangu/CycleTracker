import cv2
import os
import numpy as np
from pathlib import Path

def convert_cards_to_32x32():
    """
    Convert all cards in newCards directory to 32x32 pixels and save to newCardsCropped directory.
    """
    # Define paths - use absolute paths
    script_dir = Path(__file__).parent.absolute()
    project_root = script_dir.parent
    input_dir = project_root / "res" / "newCards"
    output_dir = project_root / "res" / "newCardsCropped"
    
    # Create output directory if it doesn't exist
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"[INFO] Input directory: {input_dir}")
    print(f"[INFO] Output directory: {output_dir}")
    print(f"[INFO] Input directory exists: {input_dir.exists()}")
    
    # Get all image files from newCards directory
    image_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tiff']
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(input_dir.glob(f"*{ext}"))
        image_files.extend(input_dir.glob(f"*{ext.upper()}"))
    
    print(f"[INFO] Found {len(image_files)} images to convert")
    
    converted_count = 0
    failed_count = 0
    
    for image_path in image_files:
        try:
            # Read the image
            img = cv2.imread(str(image_path))
            
            if img is None:
                print(f"[ERROR] Could not read image: {image_path.name}")
                failed_count += 1
                continue
            
            # Resize to 32x32
            resized_img = cv2.resize(img, (32, 32))
            
            # Create output path with same filename
            output_path = output_dir / image_path.name
            
            # Save the resized image
            success = cv2.imwrite(str(output_path), resized_img)
            
            if success:
                print(f"[SUCCESS] Converted: {image_path.name} -> {output_path.name}")
                converted_count += 1
            else:
                print(f"[ERROR] Failed to save: {output_path.name}")
                failed_count += 1
                
        except Exception as e:
            print(f"[ERROR] Error processing {image_path.name}: {str(e)}")
            failed_count += 1
    
    print(f"\n[SUMMARY]")
    print(f"Successfully converted: {converted_count} images")
    print(f"Failed conversions: {failed_count} images")
    print(f"Output directory: {output_dir.absolute()}")

if __name__ == "__main__":
    convert_cards_to_32x32()
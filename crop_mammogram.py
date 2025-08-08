import os
import cv2
import numpy as np
from tqdm import tqdm
import argparse

def crop_black_border(image):
    # Convert to grayscale if needed
    if len(image.shape) == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    # Threshold the image: background is black, breast is brighter
    _, thresh = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY)  # 15 is threshold, tune if needed

    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        # No contours found, return original image
        return image

    # Find the largest contour (assuming it's the breast)
    largest_contour = max(contours, key=cv2.contourArea)

    # Get bounding box of largest contour
    x, y, w, h = cv2.boundingRect(largest_contour)

    # Crop image to bounding box
    cropped = image[y:y+h, x:x+w]

    return cropped

def process_directory(input_dir, output_dir):
    for root, _, files in os.walk(input_dir):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                input_path = os.path.join(root, file)
                
                # Create corresponding output path
                relative_path = os.path.relpath(root, input_dir)
                output_folder = os.path.join(output_dir, relative_path)
                os.makedirs(output_folder, exist_ok=True)
                output_path = os.path.join(output_folder, file)

                # Read, crop, save
                image = cv2.imread(input_path)
                if image is None:
                    print(f"[WARNING] Could not read {input_path}")
                    continue
                
                cropped = crop_black_border(image)
                cv2.imwrite(output_path, cropped)

def parse_args():
    parser = argparse.ArgumentParser(description="Crop black borders from mammogram images.")
    parser.add_argument("--input_dir", required=True, help="Input directory with images")
    parser.add_argument("--output_dir", required=True, help="Output directory for cropped images")
    return parser.parse_args()

def main():
    args = parse_args()
    process_directory(args.input_dir, args.output_dir)

if __name__ == "__main__":
    main()



"""
Extract training images from the zip file.
Run this before training: python extract_images.py
"""

import zipfile
import os
from pathlib import Path

def extract_training_images(zip_path="brand-embodiment.zip", output_dir="training_images"):
    """Extract images from zip file to training directory"""
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    print(f"Extracting images from {zip_path} to {output_dir}...")
    
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        # Extract only image files
        image_extensions = {'.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG'}
        for file_info in zip_ref.filelist:
            if any(file_info.filename.endswith(ext) for ext in image_extensions):
                zip_ref.extract(file_info, output_path)
                print(f"Extracted: {file_info.filename}")
    
    # Count extracted images
    image_files = list(output_path.glob("*.png")) + list(output_path.glob("*.jpg")) + list(output_path.glob("*.jpeg"))
    print(f"\nExtracted {len(image_files)} images to {output_dir}")

if __name__ == "__main__":
    extract_training_images()


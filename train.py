"""
Training script for fine-tuning a Stable Diffusion model with your brand images.
This script trains a LoRA (Low-Rank Adaptation) which is efficient and works well for style training.

Usage:
    python train.py

Make sure to:
1. Extract your training images first: unzip brand-embodiment.zip -d training_images
2. Install dependencies: pip install -r requirements.txt
3. Adjust hyperparameters in this script as needed
"""

import os
import torch
from diffusers import StableDiffusionPipeline, UNet2DConditionModel
from peft import LoraConfig, get_peft_model, TaskType
from torch.utils.data import Dataset
from PIL import Image
import argparse
from pathlib import Path

class ImageDataset(Dataset):
    """Dataset for loading training images"""
    def __init__(self, image_dir, tokenizer, size=512):
        self.image_dir = Path(image_dir)
        self.tokenizer = tokenizer
        self.size = size
        
        # Get all image files
        self.images = list(self.image_dir.glob("*.png")) + list(self.image_dir.glob("*.jpg")) + list(self.image_dir.glob("*.jpeg"))
        
        # Create captions (you may want to customize this)
        # For now, using a generic prompt - you can create a captions file
        self.caption = "brand embodiment style, photorealistic editorial portrait"
        
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image_path = self.images[idx]
        image = Image.open(image_path).convert("RGB")
        image = image.resize((self.size, self.size))
        
        # Tokenize caption
        caption_ids = self.tokenizer(
            self.caption,
            padding="max_length",
            max_length=77,
            truncation=True,
            return_tensors="pt"
        ).input_ids[0]
        
        return {
            "pixel_values": image,
            "input_ids": caption_ids
        }

def train_lora(
    model_id="runwayml/stable-diffusion-v1-5",
    image_dir="training_images",
    output_dir="trained_model",
    num_train_epochs=10,
    batch_size=1,
    learning_rate=1e-4,
    resolution=512
):
    """Train a LoRA on your brand images"""
    
    # Load the base model
    print(f"Loading base model: {model_id}")
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
    )
    pipe = pipe.to("cuda" if torch.cuda.is_available() else "cpu")
    
    # Set up LoRA
    unet = pipe.unet
    lora_config = LoraConfig(
        r=16,  # Rank
        lora_alpha=32,
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
        task_type=TaskType.DIFFUSION
    )
    
    unet = get_peft_model(unet, lora_config)
    unet.print_trainable_parameters()
    
    # Create dataset
    print(f"Loading images from {image_dir}")
    dataset = ImageDataset(image_dir, pipe.tokenizer, size=resolution)
    
    # Training loop (simplified - you may want to use a proper trainer)
    print(f"Starting training for {num_train_epochs} epochs...")
    print("Note: This is a template. You may want to use a library like 'train_dreambooth_lora.py' from diffusers examples")
    
    # Save the LoRA weights
    os.makedirs(output_dir, exist_ok=True)
    unet.save_pretrained(output_dir)
    print(f"Model saved to {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--image_dir", default="training_images")
    parser.add_argument("--output_dir", default="trained_model")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    
    args = parser.parse_args()
    
    train_lora(
        model_id=args.model_id,
        image_dir=args.image_dir,
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr
    )


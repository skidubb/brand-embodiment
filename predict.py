from cog import BasePredictor, Input, Path
import torch
from PIL import Image
import numpy as np
from typing import Optional
import os
import zipfile
from diffusers import FluxPipeline
from peft import PeftModel
from huggingface_hub import hf_hub_download

HUGGINGFACE_REPO = "skidubb/brand-embodiment"
WEIGHTS_FILE = "brand-embodiment.zip"

class Predictor(BasePredictor):
    def setup(self):
        """Load the model into memory to make running multiple predictions efficient"""
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Download weights from HuggingFace
        lora_path = "trained_model"
        if not os.path.exists(lora_path):
            print(f"Downloading weights from HuggingFace: {HUGGINGFACE_REPO}...")
            weights_path = hf_hub_download(
                repo_id=HUGGINGFACE_REPO,
                filename=WEIGHTS_FILE
            )
            print("Extracting weights...")
            with zipfile.ZipFile(weights_path, 'r') as zip_ref:
                zip_ref.extractall(lora_path)
            print("Weights ready.")

        # Load FLUX model
        print("Loading FLUX model...")
        self.pipe = FluxPipeline.from_pretrained(
            "black-forest-labs/FLUX.1-dev",
            torch_dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
        )
        self.pipe = self.pipe.to(self.device)

        # Load trained LoRA weights
        if os.path.exists(lora_path):
            print(f"Loading LoRA weights from {lora_path}...")
            self.pipe.transformer = PeftModel.from_pretrained(
                self.pipe.transformer,
                lora_path,
                torch_dtype=torch.bfloat16 if self.device == "cuda" else torch.float32
            )
        else:
            print("Warning: No trained model found. Using base FLUX model only.")

        self.pipe.enable_model_cpu_offload()

    def predict(
        self,
        prompt: str = Input(
            description="Input prompt for image generation. Include 'brand embodiment style' to use your trained style",
            default="brand embodiment style, photorealistic editorial portrait"
        ),
        num_outputs: int = Input(
            description="Number of images to generate",
            ge=1,
            le=4,
            default=1
        ),
        num_inference_steps: int = Input(
            description="Number of inference steps",
            ge=1,
            le=100,
            default=28
        ),
        seed: Optional[int] = Input(
            description="Random seed. Leave blank to randomize the seed",
            default=None
        ),
        width: int = Input(
            description="Width of output image",
            ge=64,
            le=1024,
            default=1024
        ),
        height: int = Input(
            description="Height of output image",
            ge=64,
            le=1024,
            default=1024
        )
    ) -> list[Path]:
        """Run a single prediction on the model"""
        
        # Set seed for reproducibility
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
        
        output_paths = []
        
        for i in range(num_outputs):
            print(f"Generating image {i+1}/{num_outputs}...")
            with torch.autocast(self.device, dtype=torch.bfloat16):
                result = self.pipe(
                    prompt=prompt,
                    num_inference_steps=num_inference_steps,
                    width=width,
                    height=height,
                    generator=generator
                )
            
            output_path = f"/tmp/output_{i}.png"
            result.images[0].save(output_path)
            output_paths.append(Path(output_path))
        
        return output_paths

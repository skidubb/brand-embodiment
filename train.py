"""
Dataset preparation + training launcher for the brand-embodiment FLUX LoRA.

This script does NOT implement a training loop itself. It:

  1. Extracts/validates the training images (from brand-embodiment.zip via
     extract_images.py) and writes one caption .txt file per image using the
     trigger phrase "brand embodiment style".
  2. Launches the official diffusers FLUX DreamBooth LoRA training script via
     subprocess (`accelerate launch train_dreambooth_lora_flux.py ...`) with
     defaults that match what predict.py expects: base model
     black-forest-labs/FLUX.1-dev, LoRA rank 16, output written to
     trained_model/ (the same directory predict.py extracts the HF-hosted
     weights into).

Prerequisite — fetch the official diffusers example script into this
directory first (it is not vendored here):

    https://github.com/huggingface/diffusers/blob/main/examples/dreambooth/train_dreambooth_lora_flux.py

e.g.:

    curl -LO https://raw.githubusercontent.com/huggingface/diffusers/main/examples/dreambooth/train_dreambooth_lora_flux.py
    pip install -r requirements.txt
    accelerate config default

Usage:
    python train.py                 # prepare dataset, then launch training
    python train.py --dry-run       # prepare dataset, print the command only
    python train.py --max-train-steps 2000 --rank 16

Note on loading: predict.py loads the LoRA with PeftModel.from_pretrained on
pipe.transformer. The diffusers script saves pytorch_lora_weights.safetensors
(diffusers LoRA format), which FluxPipeline can also load directly via
pipe.load_lora_weights("trained_model"). Whichever loading path you use, the
weights produced here are FLUX-compatible; the old SD v1.5 UNet template that
previously lived in this file was not.

Training requires a large GPU (FLUX.1-dev is ~12B params; 80GB-class or
aggressive memory optimizations) and HF credentials with access to the gated
black-forest-labs/FLUX.1-dev repo (`huggingface-cli login`).
"""

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

from PIL import Image

from extract_images import extract_training_images

# Must match the trigger phrase predict.py advertises and the caption the
# original template trained with.
INSTANCE_PROMPT = "brand embodiment style, photorealistic editorial portrait"

TRAINING_SCRIPT = "train_dreambooth_lora_flux.py"
TRAINING_SCRIPT_URL = (
    "https://github.com/huggingface/diffusers/blob/main/examples/dreambooth/"
    "train_dreambooth_lora_flux.py"
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def prepare_dataset(zip_path="brand-embodiment.zip", image_dir="training_images",
                    caption_dir="captions"):
    """Extract training images if needed, validate them, and write captions.

    Writes one <image_stem>.txt caption file per image containing
    INSTANCE_PROMPT, preserving the "brand embodiment style" trigger phrase.
    Captions go to a sibling caption_dir (not image_dir) because the diffusers
    DreamBooth script Image.open()s every file in --instance_data_dir and
    would crash on .txt files; the script itself captions via
    --instance_prompt, which uses the same phrase.
    Returns the list of valid image paths.
    """
    image_dir = Path(image_dir)
    caption_dir = Path(caption_dir)

    # Extract from the zip if the image dir is missing/empty.
    def list_images():
        return sorted(
            p for p in image_dir.rglob("*")
            if p.suffix.lower() in IMAGE_EXTENSIONS
        )

    if not image_dir.exists() or not list_images():
        if not Path(zip_path).exists():
            sys.exit(
                f"Error: no images in {image_dir}/ and {zip_path} not found.\n"
                f"{zip_path} is gitignored; download it from the HuggingFace repo "
                "skidubb/brand-embodiment, then re-run."
            )
        extract_training_images(zip_path=zip_path, output_dir=str(image_dir))

    # Validate images and write captions.
    caption_dir.mkdir(exist_ok=True)
    valid_images = []
    for image_path in list_images():
        try:
            with Image.open(image_path) as img:
                img.verify()
        except Exception as exc:
            print(f"Skipping unreadable image {image_path}: {exc}")
            continue
        valid_images.append(image_path)
        caption_path = caption_dir / (image_path.stem + ".txt")
        caption_path.write_text(INSTANCE_PROMPT + "\n")

    if not valid_images:
        sys.exit(f"Error: no valid training images found in {image_dir}/")

    print(f"Prepared {len(valid_images)} images (captions written) in {image_dir}/")
    return valid_images


def build_training_command(args):
    """Build the accelerate launch command for the official FLUX LoRA script."""
    return [
        "accelerate", "launch", TRAINING_SCRIPT,
        "--pretrained_model_name_or_path", "black-forest-labs/FLUX.1-dev",
        "--instance_data_dir", args.image_dir,
        "--instance_prompt", INSTANCE_PROMPT,
        "--output_dir", args.output_dir,
        "--rank", str(args.rank),
        "--resolution", str(args.resolution),
        "--train_batch_size", str(args.batch_size),
        "--gradient_accumulation_steps", "4",
        "--learning_rate", str(args.lr),
        "--lr_scheduler", "constant",
        "--lr_warmup_steps", "0",
        "--max_train_steps", str(args.max_train_steps),
        "--checkpointing_steps", "500",
        "--mixed_precision", "bf16",
        "--gradient_checkpointing",
        "--guidance_scale", "1",
        "--seed", "42",
    ]


def main():
    parser = argparse.ArgumentParser(
        description="Prepare the brand-embodiment dataset and launch FLUX LoRA training."
    )
    parser.add_argument("--zip-path", default="brand-embodiment.zip")
    parser.add_argument("--image-dir", dest="image_dir", default="training_images")
    parser.add_argument(
        "--output-dir", dest="output_dir", default="trained_model",
        help="Where LoRA weights are written; predict.py loads from trained_model/.",
    )
    parser.add_argument("--rank", type=int, default=16,
                        help="LoRA rank (predict.py expects the rank-16 adapter).")
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-train-steps", type=int, default=1000)
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Prepare the dataset and print the training command without running it.",
    )
    args = parser.parse_args()

    prepare_dataset(zip_path=args.zip_path, image_dir=args.image_dir)

    command = build_training_command(args)
    printable = " ".join(shlex.quote(part) for part in command)

    if args.dry_run:
        print("Dry run — training command that would be executed:\n")
        print(printable)
        return

    if not Path(TRAINING_SCRIPT).exists():
        sys.exit(
            f"Error: {TRAINING_SCRIPT} not found in the current directory.\n"
            f"Download the official diffusers example script first:\n"
            f"  {TRAINING_SCRIPT_URL}\n"
            "e.g. curl -LO https://raw.githubusercontent.com/huggingface/diffusers/"
            "main/examples/dreambooth/train_dreambooth_lora_flux.py"
        )

    print(f"Launching: {printable}")
    result = subprocess.run(command)
    if result.returncode != 0:
        sys.exit(result.returncode)

    print(f"Training complete. LoRA weights saved to {args.output_dir}/")
    print("predict.py downloads its weights from HF repo skidubb/brand-embodiment; "
          "upload the new weights there to update the deployed model.")


if __name__ == "__main__":
    main()

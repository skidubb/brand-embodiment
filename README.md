# Brand Embodiment Model

This is a Cog model for Replicate deployment, trained on your brand images.

## Setup

1. Install Cog (already done):
   ```bash
   brew install cog
   ```

2. Extract training images:
   ```bash
   python extract_images.py
   ```
   Or manually:
   ```bash
   unzip brand-embodiment.zip -d training_images
   ```

3. Train your model (optional - if you haven't trained yet):
   ```bash
   # Install training dependencies
   pip install -r requirements.txt
   
   # Train the model (this will create a LoRA)
   python train.py
   ```
   
   **Note:** The `train.py` script is a template. For production training, consider using:
   - The official Diffusers training scripts: `train_dreambooth_lora.py`
   - Or train on a platform like RunPod, Vast.ai, or Google Colab
   
   After training, place your trained model weights in the `trained_model` directory.

4. Test locally (optional):
   ```bash
   cog predict -i prompt="brand embodiment style, a portrait"
   ```

5. Login to Replicate:
   ```bash
   cog login
   ```

6. Push to Replicate:
   ```bash
   cog push r8.im/skidubb_e/brand-embodiment
   ```

## Files

- `cog.yaml` - Configuration file for Cog (includes your training images)
- `predict.py` - Model prediction code (loads your trained LoRA)
- `train.py` - Training script template for fine-tuning
- `extract_images.py` - Script to extract images from zip
- `requirements.txt` - Python dependencies
- `brand-embodiment.zip` - Your training images (494 images)
- `README.md` - This file

## Training Your Model

The project is set up to train a LoRA (Low-Rank Adaptation) on Stable Diffusion. This is efficient and works well for style training.

**Training Options:**

1. **Local Training** (requires GPU):
   - Run `python train.py` after extracting images
   - Adjust hyperparameters in `train.py` as needed

2. **Cloud Training** (recommended):
   - Use RunPod, Vast.ai, or Google Colab
   - Upload your training images
   - Use the official Diffusers training scripts
   - Download the trained LoRA weights
   - Place them in `trained_model/` directory

3. **Replicate Training** (if available):
   - Some Replicate models support training endpoints

## Model Usage

Once deployed, your model will:
- Generate images in your brand embodiment style
- Accept prompts with "brand embodiment style" to trigger the trained style
- Support standard Stable Diffusion parameters (guidance scale, steps, etc.)

## Next Steps

1. ✅ Extract your training images
2. Train your model (locally or on cloud)
3. Place trained weights in `trained_model/` directory
4. Test locally with `cog predict`
5. Push to Replicate with `cog push`



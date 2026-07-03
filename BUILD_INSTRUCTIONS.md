# Build and Test Instructions

## Current Issue
The `cog build` command is failing with an "exec wait error". This might be resolved by logging in first.

## Steps to Build and Test

### 1. Login to Replicate (Required)
```bash
cog login
```
This will open a browser for authentication. Complete the login process.

### 2. Build the Model
```bash
cog build
```

If that still fails, try:
```bash
cog build -t brand-embodiment-local
```

### 3. Test Locally (After Successful Build)
```bash
# Test with a simple prompt
cog predict -i prompt="brand embodiment style, a portrait"

# Or test with more parameters
cog predict -i prompt="brand embodiment style, photorealistic editorial portrait" -i num_outputs=1 -i num_inference_steps=20
```

### 4. Push to Replicate (After Testing)
```bash
cog push r8.im/skidubb_e/brand-embodiment
```

Note: the GitHub Actions workflow also runs `cog push` automatically on every push to `main`.

## Training

`train.py` is a dataset-preparation + training launcher, not a training loop. It extracts and validates the training images, writes per-image captions with the "brand embodiment style" trigger phrase, then launches the official diffusers FLUX LoRA script via `accelerate`.

```bash
# 1. Get the training images (gitignored; hosted on HF repo skidubb/brand-embodiment)
#    then extract them:
python extract_images.py

# 2. Fetch the official diffusers training script into the repo root:
curl -LO https://raw.githubusercontent.com/huggingface/diffusers/main/examples/dreambooth/train_dreambooth_lora_flux.py
# (source: https://github.com/huggingface/diffusers/blob/main/examples/dreambooth/train_dreambooth_lora_flux.py)

# 3. Install dependencies and configure accelerate:
pip install -r requirements.txt
accelerate config default

# 4. Preview the exact training command without running it:
python train.py --dry-run

# 5. Train (requires a large GPU and HF access to the gated FLUX.1-dev repo):
python train.py
```

Output goes to `trained_model/` with LoRA rank 16, matching what `predict.py` expects. To update the deployed model, upload the new weights to the HF repo `skidubb/brand-embodiment` (predict.py downloads from there at setup).

## Alternative: Test Python Code Directly

If the build continues to fail, you can test the Python logic directly (without Cog):

1. Install dependencies locally:
```bash
pip3 install -r requirements.txt
```

2. Create a test script to verify the model loading works (though you'll need a GPU for full testing)

## Troubleshooting

- **Docker not running**: Make sure Docker Desktop is running
- **Authentication issues**: Run `cog login` first
- **Build errors**: Check Docker logs: `docker ps -a` to see failed containers
- **Memory issues**: The Stable Diffusion model requires significant GPU memory


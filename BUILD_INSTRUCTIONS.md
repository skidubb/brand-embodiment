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

## Alternative: Test Python Code Directly

If the build continues to fail, you can test the Python logic directly (without Cog):

1. Install dependencies locally:
```bash
pip3 install torch torchvision pillow numpy transformers diffusers accelerate peft
```

2. Create a test script to verify the model loading works (though you'll need a GPU for full testing)

## Troubleshooting

- **Docker not running**: Make sure Docker Desktop is running
- **Authentication issues**: Run `cog login` first
- **Build errors**: Check Docker logs: `docker ps -a` to see failed containers
- **Memory issues**: The Stable Diffusion model requires significant GPU memory


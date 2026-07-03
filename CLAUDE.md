# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What this is

A Replicate Cog model that serves a FLUX.1-dev LoRA for brand persona
imagery. `predict.py` loads `black-forest-labs/FLUX.1-dev` via
`FluxPipeline`, downloads LoRA weights from the HuggingFace repo
`skidubb/brand-embodiment` (zip extracted to `trained_model/`), and applies
them to the transformer. The trigger phrase is "brand embodiment style".

## Commands

```bash
# Local prediction (requires GPU + Docker)
cog predict -i prompt="brand embodiment style, a portrait"

# Push to Replicate
cog login
cog push r8.im/skidubb_e/brand-embodiment

# Training (dataset prep + launcher for the official diffusers script)
python extract_images.py            # unzip brand-embodiment.zip -> training_images/
python train.py --dry-run           # prepare dataset, print training command
python train.py                     # prepare dataset, launch accelerate training
```

`train.py` requires the official diffusers example script
`train_dreambooth_lora_flux.py` in the repo root — see the docstring in
`train.py` for the download URL. It launches
`accelerate launch train_dreambooth_lora_flux.py` against FLUX.1-dev with
LoRA rank 16, writing to `trained_model/` (the directory `predict.py` uses).

## Files

- `cog.yaml` — Cog build config; authoritative package list (requirements.txt mirrors it)
- `predict.py` — Replicate predictor (FLUX pipeline + LoRA)
- `train.py` — dataset preparation + training launcher
- `extract_images.py` — unzips training images
- `.github/workflows/push-to-replicate.yml` — CI deploy to Replicate

## Known constraints

- `brand-embodiment.zip` (494 training images) is gitignored and hosted on
  the HF repo `skidubb/brand-embodiment`; `extract_images.py` and `train.py`
  fail without downloading it first.
- `predict.py` requires a GPU and HuggingFace credentials with access to the
  gated `black-forest-labs/FLUX.1-dev` model.
- CI pushes to `r8.im/skidubb_e/brand-embodiment` on every push to `main` —
  pushing to main triggers a Replicate deploy.
- Relation to `brand-essence-sdk` is thematic only (brand persona imagery);
  there is no code dependency between the repos.

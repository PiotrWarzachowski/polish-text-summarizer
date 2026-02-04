# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Polish text summarization fine-tuning project using FLAN-T5-base. Optimized for consumer GPUs (8GB VRAM).

## Commands

All commands require the virtual environment to be activated first:
```bash
source venv/bin/activate
```

### Setup
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Training
```bash
# Quick test run
python train.py --max_samples 10 --num_epochs 1 --output_dir ./test_model

# Full training (3k samples, 3 epochs)
python train.py --output_dir ./my-model
```

### Inference
```bash
# Web interface (http://localhost:8000)
python app.py

# CLI chat mode
python chat.py
```

## Architecture

**Model**: google/flan-t5-base (~250M params, encoder-decoder seq2seq)

**Dataset**: allegro/summarization-polish-summaries-corpus
- Column names: `source` (article), `target` (summary)
- Default: 3000 training samples, 600 validation samples

**Training configuration** (train.py):
- Batch size: 1 per device, 8 gradient accumulation steps (effective batch 8)
- Optimizer: Adafactor (lower VRAM usage than AdamW)
- Learning rate: 1e-4
- Gradient checkpointing enabled
- FP16 disabled (causes NaN losses)
- Saves checkpoints every 500 steps



## Key Files

- `app.py` - FastAPI web server with streaming support
- `static/index.html` - Web interface
- `train.py` - Training script with HuggingFace Trainer

## Known Issues

- FP16 training causes NaN losses - keep `fp16=False`

## Frontend

When writing frontend the UI dont make it look like a typical AI slop. That means gradients, inter font and stuff that looks like that. Make it look profesionall, clean and corporate. Take inspiration from stripe.com website and style it accordingly.
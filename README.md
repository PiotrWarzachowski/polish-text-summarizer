# Polish Text Summarization

Minimal fine-tuning project for Polish text summarization using mT5-small. Optimized for RTX 3070 (8GB VRAM).

## Features

- Fine-tune mT5-small on Polish articles
- Interactive chat interface with streaming
- Minimal code (~130 lines)
- No hallucinations (encoder-decoder architecture)

## Setup

```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

**Note**: Always activate the venv before running scripts:
```bash
source venv/bin/activate
```

## Training

### Quick Test (verify everything works)
```bash
python train.py --max_samples 10 --num_epochs 1 --output_dir ./test_model
```

### Full Training (~2-4 hours on RTX 3070)
```bash
python train.py --output_dir ./polish-summarizer-mt5
```

**Training parameters:**
- Model: FLAN-T5-base (~250M params) - optimized for 8GB VRAM
- Dataset: allegro/summarization-polish-summaries-corpus (3k samples)
- Batch size: 1 (effective 8 with gradient accumulation)
- Mixed precision: FP16
- Gradient checkpointing: Enabled
- Expected VRAM usage: ~5-6GB
- **Training time: ~1-1.5 hours** on RTX 3070

## Usage

### Interactive Chat
```bash
python app.py
```
go to http://localhost:8000
Paste your Polish article, press Summarize button and enjoy your results.

### Example
<img width="1161" height="1013" alt="image" src="https://github.com/user-attachments/assets/74b6ad12-441f-4c88-bfcb-dfa7635169c1" />

## Customization

### Adjust batch size (if OOM errors)
```bash
python train.py --batch_size 1
```

### Change number of epochs
```bash
python train.py --num_epochs 5
```

## Memory Management

- **Gradient checkpointing**: Reduces memory by recomputing activations
- **FP16 training**: Halves memory usage with minimal quality loss
- **Small batch size**: Fits in 8GB VRAM comfortably
- **Gradient accumulation**: Maintains effective large batch size

## Model Details

- **Base**: google/flan-t5-base
- **Parameters**: ~250M
- **Input length**: 512 tokens
- **Output length**: 128 tokens
- **Language**: Multilingual (medium Polish support) Output may be lacking of polish characters

## Troubleshooting

**Out of Memory?**
- Reduce `--batch_size 1`
- Close other GPU applications
- Monitor with `nvidia-smi`

**Slow training?**
- Ensure CUDA is available: `python -c "import torch; print(torch.cuda.is_available())"`
- Check GPU usage: `nvidia-smi`

**Poor summaries?**
- Train longer: `--num_epochs 5`
- Ensure using correct model path in app.py

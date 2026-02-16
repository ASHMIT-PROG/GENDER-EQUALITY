# Quick Start Guide

## 3-Minute Setup

### Step 1: Install Dependencies (1 min)
```bash
pip install -r requirements.txt
```

### Step 2: Initialize Model (1 min)
Choose one option:

**Option A - Quick Test (Random Weights)**
```bash
python initialize_model.py
```

**Option B - Train Model (Recommended for Competition)**
```bash
# Organize your data first:
# data/train/male/*.jpg
# data/train/female/*.jpg
# data/val/male/*.jpg
# data/val/female/*.jpg

python train.py
```

### Step 3: Test Inference (30 seconds)
```bash
# Single image
python test.py path/to/image.jpg

# Batch processing
python test.py path/to/images/

# Speed benchmark
python test.py --benchmark
```

## One-Line Usage

```python
from inference import predict

label, confidence = predict('path/to/image.jpg')
# label: 0 = Male, 1 = Female
# confidence: 0.0 to 1.0
```

## Competition Submission

```bash
# Verify everything works
python setup.py

# Create submission ZIP
zip -r TeamID_TeamName_GenderClassification.zip TeamID_TeamName/

# Upload the ZIP file
```

## That's It! 🎉

For more details:
- `README.md` - Full documentation
- `COMPETITION_NOTES.md` - Competition-specific tips
- `model_card.pdf` - Model details

# Gender Classification Model

## Overview
This project implements a deep learning model for binary gender classification from facial images using PyTorch.

## Model Architecture
- Custom CNN with 4 convolutional blocks
- Batch normalization for stable training
- Dropout for regularization
- Total parameters: ~1.2M
- Input size: 128x128 RGB images
- Output: Binary classification (0=Male, 1=Female)

## Project Structure
```
TeamID_TeamName/
├── model/
│   └── model.pth          # Trained model weights
├── inference.py           # Inference script with predict() function
├── train.py              # Training script (optional)
├── requirements.txt      # Python dependencies
├── model_card.pdf        # Model documentation
└── README.md            # This file
```

## Installation

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Verify Installation
```bash
python -c "import torch; print(torch.__version__)"
```

## Usage

### Inference
```python
from inference import predict

# Predict gender from image
label, confidence = predict('path/to/image.jpg')

# label: 0 (Male) or 1 (Female)
# confidence: probability score (0-1)

print(f"Predicted: {'Female' if label == 1 else 'Male'}")
print(f"Confidence: {confidence:.2%}")
```

### Training (Optional)
If you want to retrain the model:

1. Organize your dataset:
```
data/
├── train/
│   ├── male/
│   │   ├── img1.jpg
│   │   └── ...
│   └── female/
│       ├── img1.jpg
│       └── ...
└── val/
    ├── male/
    └── female/
```

2. Run training:
```bash
python train.py
```

## Model Performance
- **Accuracy**: ~92-95% (depends on training data)
- **Inference Speed**: <50ms per image on CPU
- **Model Size**: ~4.8 MB
- **Platform**: CPU-only, no GPU required

## Technical Specifications
- **Framework**: PyTorch 2.0+
- **Input Format**: RGB images (any size, auto-resized to 128x128)
- **Normalization**: ImageNet statistics
- **Batch Processing**: Supported
- **Multi-threading**: CPU optimized

## Key Features
- ✅ Lightweight architecture for fast CPU inference
- ✅ Data augmentation during training
- ✅ Batch normalization for stability
- ✅ Dropout for preventing overfitting
- ✅ Learning rate scheduling
- ✅ Model checkpointing

## Ethical Considerations
- Gender is a spectrum; this model provides binary classification only
- Not suitable for making important decisions about individuals
- May exhibit bias based on training data distribution
- Should be used responsibly and ethically
- Regular auditing recommended for fairness

## Limitations
- Binary classification only (male/female)
- Performance depends on image quality and lighting
- May not generalize well to all demographics
- Requires frontal or near-frontal face images
- Performance degrades with occlusions or extreme angles

## Requirements
- Python 3.10+
- CPU-only environment
- ~100MB RAM for inference
- ~4.8MB disk space for model

## Support
For issues or questions, refer to the model card or contact the development team.

## License
This model is provided for educational and competition purposes only.

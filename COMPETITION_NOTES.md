# Competition Submission Checklist

## Pre-Submission Checklist

### 1. File Structure ✓
Ensure your submission follows this exact structure:
```
TeamID_TeamName/
├── model/
│   └── model.pth          ← MUST EXIST
├── inference.py           ← MUST EXIST
├── requirements.txt       ← MUST EXIST
├── model_card.pdf         ← MUST EXIST
└── README.md             ← MUST EXIST
```

### 2. Model File
- [ ] `model/model.pth` exists and is properly trained
- [ ] Model size is reasonable (<50MB recommended)
- [ ] Model loads successfully on CPU
- [ ] No GPU dependencies

### 3. Inference Function
- [ ] `inference.py` contains `predict(image_path)` function
- [ ] Function returns `(label, confidence)` tuple
- [ ] Label is integer: 0 (Male) or 1 (Female)
- [ ] Confidence is float between 0 and 1
- [ ] No internet access required
- [ ] No hardcoded predictions

### 4. Dependencies
- [ ] All dependencies listed in `requirements.txt`
- [ ] Only PyTorch and standard packages
- [ ] No TensorFlow, Keras, or ONNX
- [ ] All packages installable via pip

### 5. Model Card
- [ ] `model_card.pdf` is complete
- [ ] Contains dataset information
- [ ] Includes architecture details
- [ ] Lists number of parameters
- [ ] Describes training strategy
- [ ] Addresses ethical considerations

### 6. Testing
- [ ] Test inference on sample images
- [ ] Verify inference speed (<100ms recommended)
- [ ] Check model size
- [ ] Test on CPU only
- [ ] Verify no internet access needed

## Quick Test Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Test inference
python -c "from inference import predict; print(predict('test.jpg'))"

# Run test suite
python test.py test_image.jpg

# Check model size
ls -lh model/model.pth

# Benchmark speed
python test.py --benchmark
```

## Evaluation Criteria Weights

1. **Accuracy (45%)** - Primary metric
   - Goal: >90% accuracy
   - Test on hidden dataset

2. **F1-Score (20%)** - Balance metric
   - Goal: >0.90 F1-score
   - Considers precision and recall

3. **Inference Speed (15%)** - Efficiency
   - Goal: <50ms per image on CPU
   - No GPU available during evaluation

4. **Model Size (10%)** - Compactness
   - Goal: <10MB
   - Smaller is better (within accuracy limits)

5. **Robustness (10%)** - Noise handling
   - Tested with noisy/augmented images
   - Should maintain >85% accuracy

## Optimization Tips

### For Accuracy
- Use data augmentation during training
- Balance your training dataset (equal male/female samples)
- Use multiple datasets for diversity
- Fine-tune on validation set
- Consider ensemble methods (if size permits)

### For Speed
- Use lightweight architectures (MobileNet, EfficientNet)
- Reduce input size (128x128 is good balance)
- Minimize unnecessary preprocessing
- Use batch normalization instead of heavy regularization
- Profile and optimize bottlenecks

### For Size
- Use pruning techniques
- Reduce number of channels
- Use depthwise separable convolutions
- Remove unnecessary layers
- Quantize weights (if supported)

### For Robustness
- Train with noise augmentation
- Add random blur/JPEG compression to training
- Use color jitter and brightness variations
- Test on low-quality images
- Add dropout for regularization

## Common Pitfalls to Avoid

❌ Using GPU-only code
❌ Requiring internet access
❌ Hardcoding predictions
❌ Not following file structure exactly
❌ Using wrong model format (TensorFlow, ONNX)
❌ Exceeding reasonable model size (>100MB)
❌ Slow inference (>200ms per image)
❌ Missing required files
❌ Incorrect predict() function signature
❌ Not testing on CPU before submission

## Final Submission Steps

1. **Test Everything**
   ```bash
   python setup.py
   python test.py sample.jpg
   python test.py --benchmark
   ```

2. **Verify Structure**
   ```bash
   tree TeamID_TeamName/
   # or
   ls -R TeamID_TeamName/
   ```

3. **Create ZIP**
   ```bash
   zip -r TeamID_TeamName_GenderClassification.zip TeamID_TeamName/
   ```

4. **Verify ZIP**
   ```bash
   unzip -l TeamID_TeamName_GenderClassification.zip
   ```

5. **Final Check**
   - [ ] ZIP file named correctly
   - [ ] All required files included
   - [ ] No unnecessary files (data, logs, etc.)
   - [ ] model.pth is trained (not random)
   - [ ] Tested inference works

## Emergency Troubleshooting

### Model won't load
```python
# Check model file exists
import os
print(os.path.exists('model/model.pth'))

# Try loading manually
import torch
model_dict = torch.load('model/model.pth', map_location='cpu')
print(model_dict.keys())
```

### Slow inference
```python
# Profile your code
import cProfile
cProfile.run('predict("test.jpg")')

# Check image preprocessing time
# Reduce image size or simplify transforms
```

### Wrong predictions
```python
# Check data preprocessing matches training
# Verify normalization values
# Test on diverse images
# Check for data leakage
```

## Contact Information
For issues during submission, contact the organizers immediately.

Good luck! 🚀

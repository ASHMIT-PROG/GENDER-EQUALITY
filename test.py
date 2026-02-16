"""
Test and demonstration script for the gender classification model

This script shows how to:
1. Use the predict() function for single images
2. Process multiple images
3. Evaluate model performance
"""

import os
import time
from pathlib import Path
from inference import predict

def test_single_image(image_path):
    """Test prediction on a single image"""
    print(f"\n{'='*60}")
    print("Testing Single Image Prediction")
    print(f"{'='*60}")
    print(f"Image: {image_path}")
    
    start_time = time.time()
    label, confidence = predict(image_path)
    inference_time = (time.time() - start_time) * 1000  # ms
    
    gender = "Female" if label == 1 else "Male"
    
    print(f"\nResults:")
    print(f"  Predicted Gender: {gender}")
    print(f"  Label: {label}")
    print(f"  Confidence: {confidence:.4f} ({confidence*100:.2f}%)")
    print(f"  Inference Time: {inference_time:.2f}ms")
    
    return label, confidence

def test_batch_images(image_dir):
    """Test prediction on multiple images"""
    print(f"\n{'='*60}")
    print("Testing Batch Prediction")
    print(f"{'='*60}")
    
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    image_files = [
        f for f in Path(image_dir).iterdir()
        if f.suffix.lower() in image_extensions
    ]
    
    if not image_files:
        print(f"No images found in {image_dir}")
        return
    
    print(f"Found {len(image_files)} images\n")
    
    results = []
    total_time = 0
    
    for i, img_path in enumerate(image_files, 1):
        start_time = time.time()
        label, confidence = predict(str(img_path))
        inference_time = (time.time() - start_time) * 1000
        
        total_time += inference_time
        gender = "Female" if label == 1 else "Male"
        
        results.append({
            'file': img_path.name,
            'label': label,
            'gender': gender,
            'confidence': confidence,
            'time_ms': inference_time
        })
        
        print(f"{i:3d}. {img_path.name:30s} -> {gender:6s} (conf: {confidence:.3f}, {inference_time:5.1f}ms)")
    
    # Summary statistics
    print(f"\n{'='*60}")
    print("Summary Statistics")
    print(f"{'='*60}")
    print(f"Total Images: {len(results)}")
    print(f"Average Inference Time: {total_time/len(results):.2f}ms")
    print(f"Total Time: {total_time:.2f}ms")
    
    male_count = sum(1 for r in results if r['label'] == 0)
    female_count = sum(1 for r in results if r['label'] == 1)
    print(f"\nPredictions:")
    print(f"  Male: {male_count} ({male_count/len(results)*100:.1f}%)")
    print(f"  Female: {female_count} ({female_count/len(results)*100:.1f}%)")
    
    avg_confidence = sum(r['confidence'] for r in results) / len(results)
    print(f"\nAverage Confidence: {avg_confidence:.3f}")
    
    return results

def benchmark_speed(num_iterations=100):
    """Benchmark inference speed"""
    print(f"\n{'='*60}")
    print(f"Speed Benchmark ({num_iterations} iterations)")
    print(f"{'='*60}")
    
    # Create a dummy test
    print("Creating test image...")
    from PIL import Image
    import numpy as np
    
    # Create random RGB image
    test_img = Image.fromarray(np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8))
    test_img.save('test_image.jpg')
    
    print(f"Running {num_iterations} predictions...")
    times = []
    
    for i in range(num_iterations):
        start_time = time.time()
        predict('test_image.jpg')
        times.append((time.time() - start_time) * 1000)
    
    # Clean up
    os.remove('test_image.jpg')
    
    print(f"\nResults:")
    print(f"  Mean: {np.mean(times):.2f}ms")
    print(f"  Median: {np.median(times):.2f}ms")
    print(f"  Min: {np.min(times):.2f}ms")
    print(f"  Max: {np.max(times):.2f}ms")
    print(f"  Std Dev: {np.std(times):.2f}ms")
    
    return times

def evaluate_model(test_dir):
    """
    Evaluate model on a test dataset
    
    Expected structure:
    test_dir/
        male/
            img1.jpg
            img2.jpg
        female/
            img1.jpg
            img2.jpg
    """
    print(f"\n{'='*60}")
    print("Model Evaluation")
    print(f"{'='*60}")
    
    male_dir = Path(test_dir) / 'male'
    female_dir = Path(test_dir) / 'female'
    
    if not male_dir.exists() or not female_dir.exists():
        print(f"Error: Expected directories not found")
        print(f"  Looking for: {male_dir} and {female_dir}")
        return
    
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    
    # Get all images
    male_images = [f for f in male_dir.iterdir() if f.suffix.lower() in image_extensions]
    female_images = [f for f in female_dir.iterdir() if f.suffix.lower() in image_extensions]
    
    print(f"Male images: {len(male_images)}")
    print(f"Female images: {len(female_images)}")
    print(f"Total images: {len(male_images) + len(female_images)}\n")
    
    # Predict all
    correct = 0
    total = 0
    
    true_positives = 0
    false_positives = 0
    true_negatives = 0
    false_negatives = 0
    
    print("Processing male images...")
    for img_path in male_images:
        label, conf = predict(str(img_path))
        total += 1
        if label == 0:  # Correct (male)
            correct += 1
            true_negatives += 1
        else:  # Incorrect (predicted female)
            false_positives += 1
    
    print("Processing female images...")
    for img_path in female_images:
        label, conf = predict(str(img_path))
        total += 1
        if label == 1:  # Correct (female)
            correct += 1
            true_positives += 1
        else:  # Incorrect (predicted male)
            false_negatives += 1
    
    # Calculate metrics
    accuracy = correct / total if total > 0 else 0
    
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    print(f"\n{'='*60}")
    print("Evaluation Results")
    print(f"{'='*60}")
    print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print(f"\nConfusion Matrix:")
    print(f"  True Negatives (Male correctly classified): {true_negatives}")
    print(f"  False Positives (Male predicted as Female): {false_positives}")
    print(f"  True Positives (Female correctly classified): {true_positives}")
    print(f"  False Negatives (Female predicted as Male): {false_negatives}")

if __name__ == '__main__':
    import sys
    
    print("="*60)
    print("Gender Classification Model - Test Script")
    print("="*60)
    
    if len(sys.argv) > 1:
        arg = sys.argv[1]
        
        if arg == '--benchmark':
            # Run speed benchmark
            benchmark_speed(100)
        
        elif arg == '--evaluate':
            # Evaluate on test directory
            if len(sys.argv) > 2:
                evaluate_model(sys.argv[2])
            else:
                print("Usage: python test.py --evaluate <test_directory>")
        
        elif os.path.isfile(arg):
            # Single image test
            test_single_image(arg)
        
        elif os.path.isdir(arg):
            # Batch test
            test_batch_images(arg)
        
        else:
            print(f"Invalid argument: {arg}")
            print("\nUsage:")
            print("  python test.py <image_path>           - Test single image")
            print("  python test.py <directory>            - Test batch of images")
            print("  python test.py --benchmark            - Run speed benchmark")
            print("  python test.py --evaluate <test_dir>  - Evaluate model")
    
    else:
        print("\nUsage:")
        print("  python test.py <image_path>           - Test single image")
        print("  python test.py <directory>            - Test batch of images")
        print("  python test.py --benchmark            - Run speed benchmark")
        print("  python test.py --evaluate <test_dir>  - Evaluate model")
        print("\nExample:")
        print("  python test.py sample.jpg")
        print("  python test.py images/")
        print("  python test.py --benchmark")
        print("  python test.py --evaluate data/test/")

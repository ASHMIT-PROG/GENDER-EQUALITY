#!/usr/bin/env python3
"""
Quick Setup Script for Gender Classification Model

This script helps you set up the environment and test the model.
"""

import os
import sys
import subprocess

def check_python_version():
    """Check if Python version is compatible"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8 or higher required")
        print(f"   Current version: {version.major}.{version.minor}.{version.micro}")
        return False
    print(f"✓ Python version: {version.major}.{version.minor}.{version.micro}")
    return True

def install_dependencies():
    """Install required packages"""
    print("\n📦 Installing dependencies...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt", "-q"])
        print("✓ Dependencies installed successfully")
        return True
    except subprocess.CalledProcessError:
        print("❌ Failed to install dependencies")
        print("   Try: pip install -r requirements.txt")
        return False

def check_torch():
    """Check if PyTorch is installed correctly"""
    try:
        import torch
        print(f"✓ PyTorch version: {torch.__version__}")
        return True
    except ImportError:
        print("❌ PyTorch not found")
        return False

def initialize_model():
    """Initialize model weights"""
    print("\n🔧 Initializing model...")
    if os.path.exists('model/model.pth'):
        response = input("   model.pth already exists. Overwrite? (y/N): ")
        if response.lower() != 'y':
            print("✓ Keeping existing model")
            return True
    
    try:
        subprocess.check_call([sys.executable, "initialize_model.py"])
        print("✓ Model initialized")
        return True
    except subprocess.CalledProcessError:
        print("❌ Failed to initialize model")
        return False

def test_inference():
    """Test inference function"""
    print("\n🧪 Testing inference...")
    try:
        from inference import predict
        print("✓ Inference module loaded successfully")
        print("   Note: Inference requires a valid image to test predictions")
        return True
    except Exception as e:
        print(f"❌ Inference test failed: {e}")
        return False

def print_next_steps():
    """Print what to do next"""
    print("\n" + "="*60)
    print("SETUP COMPLETE!")
    print("="*60)
    print("\n📝 Next Steps:")
    print("\n1. Test inference:")
    print("   from inference import predict")
    print("   label, conf = predict('path/to/image.jpg')")
    print("\n2. Train the model (recommended):")
    print("   python train.py")
    print("\n3. Check the README.md for detailed usage")
    print("\n4. Review model_card.pdf for model details")
    print("\n" + "="*60)

def main():
    """Main setup flow"""
    print("="*60)
    print("Gender Classification Model - Quick Setup")
    print("="*60)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Install dependencies
    if not install_dependencies():
        sys.exit(1)
    
    # Check PyTorch
    if not check_torch():
        sys.exit(1)
    
    # Initialize model
    if not initialize_model():
        print("\n⚠️  Warning: Model not initialized")
        print("   You can initialize it later with: python initialize_model.py")
    
    # Test inference
    if not test_inference():
        print("\n⚠️  Warning: Inference test failed")
        print("   Make sure model/model.pth exists")
    
    # Print next steps
    print_next_steps()

if __name__ == '__main__':
    main()

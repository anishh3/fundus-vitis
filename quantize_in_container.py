"""
Vitis AI Container Quantization Script
======================================
Run this INSIDE the Vitis AI Docker container.

Usage:
    python quantize_in_container.py --model /workspace/rop_model_deploy.keras
"""

import os
import argparse
import numpy as np
import tensorflow as tf
from tensorflow import keras

# Vitis AI imports
from tensorflow_model_optimization.quantization.keras import vitis_quantize


def representative_dataset(num_samples=100):
    """Generate calibration dataset."""
    for _ in range(num_samples):
        # Typical retinal image: 224x224 RGB, normalized to [0,1]
        sample = np.random.randn(1, 224, 224, 3).astype(np.float32)
        sample = (sample - sample.min()) / (sample.max() - sample.min() + 1e-8)
        yield [sample]


def quantize_model(model_path, output_dir, calib_samples=100):
    """Quantize model for Vitis AI."""
    print(f"[INFO] Loading model from {model_path}")
    model = keras.models.load_model(model_path, safe_mode=False)

    print("[INFO] Running post-training quantization...")
    quantized = vitis_quantize(
        model,
        calib_dataset=list(representative_dataset(calib_samples)),
        calib_steps=calib_samples,
        batch_size=1
    )

    # Save quantized model
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'quantized_model.tf')

    tf.saved_model.save(quantized, output_path)
    print(f"[SUCCESS] Quantized model saved to: {output_path}")

    return quantized


def main():
    parser = argparse.ArgumentParser(description="Vitis AI Quantization")
    parser.add_argument('--model', type=str, required=True,
                        help='Path to input Keras model')
    parser.add_argument('--output', type=str, default='quantized_model',
                        help='Output directory')
    parser.add_argument('--calib_samples', type=int, default=100,
                        help='Calibration samples')

    args = parser.parse_args()

    tf.get_logger().setLevel('ERROR')
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

    quantize_model(args.model, args.output, args.calib_samples)

    print("\n[NEXT STEP] Compile for your target:")
    print(f"  vai_c_tensorflow2 \\")
    print(f"    --model {args.output}/quantized_model.tf \\")
    print(f"    --arch /opt/vitis_ai/compiler/arch/<YOUR_ARCH>/arch.json \\")
    print(f"    --output_dir ./compiled")


if __name__ == '__main__':
    main()

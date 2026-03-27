"""
Vitis AI Quantization Script for TensorFlow/Keras ROP Model
============================================================
This script quantizes the Keras model for deployment on Vitis AI accelerators.

Prerequisites (run on Vitis AI container):
    pip install tensorflow-model-optimization

Usage:
    # Step 1: Export SavedModel
    python quantize_model.py --model phaseB_retina_model.keras --savedmodel ./savedmodel

    # Step 2: Quantize
    python quantize_model.py --model phaseB_retina_model.keras --output ./quantized

    # Step 3: Compile for your target (example)
    vai_c_tensorflow2 --model ./quantized/quantized_model.tf --arch /path/to/arch.json -o ./compiled
"""

import os
import argparse
import numpy as np
import tensorflow as tf
from tensorflow import keras

# Vitis AI quantizer - these imports work in Vitis AI container
try:
    from tensorflow_model_optimization.quantization.keras import vitis_quantize
    from tensorflow_model_optimization.quantization.keras.vitisAnnotate import vitis_annotate_layer
    VITIS_QUANT_AVAILABLE = True
except ImportError:
    VITIS_QUANT_AVAILABLE = False
    print("[WARNING] tensorflow-model-optimization not found. Running in simulation mode.")


def load_model(model_path):
    """Load Keras model from file."""
    print(f"[INFO] Loading model from {model_path}")
    model = keras.models.load_model(model_path, safe_mode=False)
    return model


def representative_dataset_gen(num_samples=100):
    """
    Generate representative dataset for quantization calibration.
    Replace this with actual calibration data from your dataset.
    """
    print(f"[INFO] Generating {num_samples} representative samples...")
    for i in range(num_samples):
        # Typical medical image normalization
        # Replace with actual image loading and preprocessing
        sample = np.random.randn(1, 224, 224, 3).astype(np.float32)
        # Normalize to [0, 1] range (adjust based on your training preprocessing)
        sample = (sample - sample.min()) / (sample.max() - sample.min() + 1e-8)
        yield [sample]


def check_weight_shapes(model):
    """Check for common weight shape issues before quantization."""
    print("\n[INFO] Checking weight shapes...")
    issues_found = False

    for layer in model.layers:
        weights = layer.get_weights()
        if not weights:
            continue

        for i, w in enumerate(weights):
            if len(w.shape) == 4:  # 4D weight (conv kernels)
                h, w_dim, c_in, c_out = w.shape

                # Check for PyTorch-style weights (N,C,H,W) being interpreted wrong
                if c_in > 100 and c_out > 100:
                    print(f"  [WARNING] Layer '{layer.name}' weight[{i}]: shape={w.shape}")
                    print(f"    Possible PyTorch format (N,C,H,W) detected!")
                    print(f"    TensorFlow expects (H,W,C_in,C_out)")
                    issues_found = True

                # MobileNetV2 first conv: (3,3,3,32) - standard
                if layer.name == 'Conv1' or 'conv' in layer.name.lower():
                    if h == 3 and w_dim == 3 and c_in == 3 and c_out == 32:
                        print(f"  [OK] {layer.name}: Standard first conv layer shape {w.shape}")

    if issues_found:
        print("\n[ERROR] Weight shape issues detected!")
        print("  Your model weights appear to be in PyTorch format.")
        print("  Convert weights to TensorFlow format before quantization.")
        return False

    print("[INFO] Weight shape check complete.")
    return True


def export_to_savedmodel(model, output_dir):
    """Export Keras model to TensorFlow SavedModel format for Vitis."""
    print(f"[INFO] Exporting to SavedModel: {output_dir}")

    import shutil
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)

    # Create a fresh model with the same architecture using Keras functional API
    from tensorflow.keras import Input, Model

    # Get input shape from model
    input_shape = model.input_shape[1:]  # Remove batch dim

    # Build fresh model
    inputs = Input(shape=input_shape, name='input_1')

    # Re-build the exact same model structure
    x = model(inputs, training=False)  # Pass through existing model

    new_model = Model(inputs=inputs, outputs=x)

    # Copy weights from original model
    print("[INFO] Copying weights to new model...")
    new_model.set_weights(model.get_weights())

    # Simple export without signatures first
    print("[INFO] Saving model...")
    tf.saved_model.save(new_model, output_dir)

    print(f"[INFO] SavedModel exported to: {output_dir}")
    return output_dir


def quantize_model_vitis(model, output_dir, calib_samples=100):
    """Quantize model using Vitis AI quantizer."""
    if not VITIS_QUANT_AVAILABLE:
        print("[ERROR] Vitis quantization libraries not available.")
        print("  Run this script inside the Vitis AI container:")
        print("  docker run -it xilinx/vitis-ai:latest /bin/bash")
        return None

    print("[INFO] Starting Vitis quantization...")

    # Generate calibration dataset
    calib_dataset = list(representative_dataset_gen(calib_samples))

    # Perform quantization
    quantized = vitis_quantize(
        model,
        calib_dataset=calib_dataset,
        calib_steps=calib_samples,
        batch_size=1
    )

    # Save quantized model
    os.makedirs(output_dir, exist_ok=True)
    quantized_path = os.path.join(output_dir, 'quantized_model.tf')
    tf.saved_model.save(quantized, quantized_path)

    print(f"[INFO] Quantized model saved to: {quantized_path}")
    return quantized


def main():
    parser = argparse.ArgumentParser(
        description="Vitis AI Quantization Script for ROP Detection Model"
    )
    parser.add_argument(
        '--model',
        type=str,
        default='phaseB_retina_model.keras',
        help='Path to input Keras model (.keras or .h5)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='quantized_model',
        help='Output directory for quantized model'
    )
    parser.add_argument(
        '--savedmodel',
        type=str,
        default='savedmodel',
        help='Output directory for SavedModel'
    )
    parser.add_argument(
        '--calib_samples',
        type=int,
        default=100,
        help='Number of calibration samples for quantization'
    )
    parser.add_argument(
        '--skip_quantize',
        action='store_true',
        help='Only export to SavedModel, skip quantization'
    )

    args = parser.parse_args()

    # Suppress TF warnings
    tf.get_logger().setLevel('ERROR')
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

    # Validate input
    if not os.path.exists(args.model):
        print(f"[ERROR] Model file not found: {args.model}")
        return

    # Load model
    model = load_model(args.model)

    print("\n" + "="*60)
    print("MODEL SUMMARY")
    print("="*60)
    model.summary()

    # Check weights before quantization
    check_weight_shapes(model)

    # Export to SavedModel first
    print("\n[STEP 1] Exporting to SavedModel format...")
    export_to_savedmodel(model, args.savedmodel)

    if args.skip_quantize:
        print("\n[INFO] Skipping quantization (--skip_quantize set)")
        print(f"\nTo quantize, run: python {__file__} --model {args.model} --output {args.output}")
        return

    # Quantize
    print("\n[STEP 2] Quantizing model...")
    quantized = quantize_model_vitis(model, args.output, args.calib_samples)

    if quantized:
        print("\n" + "="*60)
        print("QUANTIZATION COMPLETE")
        print("="*60)
        print(f"  SavedModel:     {args.savedmodel}")
        print(f"  Quantized:      {args.output}")
        print(f"\n[NEXT STEPS]")
        print(f"  1. Compile for your Vitis target:")
        print(f"     vai_c_tensorflow2 \\")
        print(f"       --model {args.output}/quantized_model.tf \\")
        print(f"       --arch /opt/vitis_ai/compiler/arch/DPUCADX8G/U200/arch.json \\")
        print(f"       --output_dir ./compiled")
    else:
        print("\n[ERROR] Quantization failed. Check Vitis AI container setup.")


if __name__ == '__main__':
    main()

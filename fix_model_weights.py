"""
Fix Model Weights - Convert from PyTorch to TensorFlow Format
=============================================================
The MobileNetV2 weights in your model are in PyTorch format (OIHW).
This script converts them to TensorFlow format (HWIO).

Run this BEFORE quantization to fix the weight shape mismatch.
"""

import os
import argparse
import numpy as np
import tensorflow as tf
from tensorflow import keras


def transpose_conv_weights(weights, layer_type='conv2d'):
    """
    Transpose conv weights from PyTorch (OIHW) to TensorFlow (HWIO) format.

    PyTorch: (out_channels, in_channels, height, width)
    TF:      (height, width, in_channels, out_channels)
    """
    if len(weights.shape) == 4:
        # Transpose from (O, I, H, W) to (H, W, I, O)
        return np.transpose(weights, (2, 3, 1, 0))
    return weights


def fix_model_weights(model_path, output_path=None):
    """
    Fix the weight format in a Keras model.

    Args:
        model_path: Path to input .keras model with wrong weight format
        output_path: Path to save corrected model (optional, overwrites if None)
    """
    print(f"[INFO] Loading model from: {model_path}")
    model = keras.models.load_model(model_path, safe_mode=False)

    if output_path is None:
        output_path = model_path

    print("\n[FIXING] Converting weights from PyTorch (OIHW) to TensorFlow (HWIO) format...")

    fixed_count = 0
    for layer in model.layers:
        weights = layer.get_weights()
        if not weights:
            continue

        new_weights = []
        for w in weights:
            if len(w.shape) == 4:
                old_shape = w.shape
                new_w = transpose_conv_weights(w)
                new_shape = new_w.shape

                # Only fix if it's a pointwise conv with transposed dimensions
                if old_shape[0] == old_shape[1] == 1:  # 1x1 conv
                    if old_shape[2] != new_shape[2] or old_shape[3] != new_shape[3]:
                        print(f"  FIXED: {layer.name} weight: {old_shape} >> {new_shape}")
                        fixed_count += 1
                        new_weights.append(new_w)
                    else:
                        new_weights.append(w)
                elif old_shape[0] == old_shape[1] == 3:  # 3x3 conv
                    # This is likely the first conv - check if it's wrong
                    h, w, c_in, c_out = new_shape
                    if c_in == 3 and c_out == 32 and h == 3:
                        print(f"  OK: {layer.name} first conv layer looks correct: {new_shape}")
                        new_weights.append(w)
                    else:
                        print(f"  CHECK: {layer.name} 3x3 conv: {old_shape} -> {new_shape}")
                        new_weights.append(w)
                else:
                    new_weights.append(w)
            else:
                new_weights.append(w)

        try:
            layer.set_weights(new_weights)
        except Exception as e:
            print(f"  [ERROR] Could not set weights for layer '{layer.name}': {e}")

    print(f"\n[INFO] Fixed {fixed_count} layers with incorrect weight format")

    # Verify the fix
    print("\n[VERIFYING] Running forward pass with random input...")
    try:
        dummy_input = np.random.randn(1, 224, 224, 3).astype(np.float32)
        output = model.predict(dummy_input, verbose=0)
        print(f"  Forward pass: OK (output shape: {output.shape})")
    except Exception as e:
        print(f"  Forward pass: FAILED - {e}")
        print("\n  [ERROR] Weight fix may have caused issues!")
        print("  The model architecture may not match the weight dimensions.")
        return None

    # Save fixed model
    print(f"\n[SAVING] Saving fixed model to: {output_path}")
    model.save(output_path, overwrite=True)
    print("[SUCCESS] Fixed model saved!")

    return model


def main():
    parser = argparse.ArgumentParser(
        description="Fix model weights from PyTorch to TensorFlow format"
    )
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help='Path to input .keras model with PyTorch weight format'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output path (default: overwrites input)'
    )
    parser.add_argument(
        '--backup',
        action='store_true',
        default=True,
        help='Create backup of original model (default: True)'
    )

    args = parser.parse_args()

    if not os.path.exists(args.model):
        print(f"[ERROR] Model file not found: {args.model}")
        return

    # Create backup
    if args.backup and args.output is None:
        backup_path = args.model + '.backup'
        print(f"[BACKUP] Copying original to: {backup_path}")
        import shutil
        shutil.copy2(args.model, backup_path)

    # Fix weights
    result = fix_model_weights(args.model, args.output)

    if result:
        print("\n" + "="*60)
        print("WEIGHT FIX COMPLETE")
        print("="*60)
        print(f"\nFixed model: {args.output or args.model}")
        print("\nNext steps:")
        print("  1. Re-run quantization:")
        print(f"     python quantize_model.py --model {args.output or args.model}")
        print("  2. If issues persist, the model architecture may need rebuilding")


if __name__ == '__main__':
    tf.get_logger().setLevel('ERROR')
    main()

"""
Model Validation Script for Vitis AI Deployment
================================================
Checks the Keras model for common issues before quantization.

Usage:
    python validate_model.py --model phaseB_retina_model.keras
"""

import os
import argparse
import numpy as np
import tensorflow as tf
from tensorflow import keras


def validate_model(model_path):
    """Validate model architecture and weights."""
    print(f"[INFO] Loading model from: {model_path}")
    model = keras.models.load_model(model_path)

    print("\n" + "="*60)
    print("MODEL VALIDATION REPORT")
    print("="*60)

    # 1. Basic architecture info
    print("\n[1] Model Architecture:")
    print(f"    Input shape: {model.input_shape}")
    print(f"    Output shape: {model.output_shape}")
    print(f"    Total layers: {len(model.layers)}")

    # 2. Check first conv layer (where shape mismatches often occur)
    print("\n[2] First Convolutional Layer Check:")
    for i, layer in enumerate(model.layers):
        if 'conv' in layer.name.lower() or 'conv' in layer.__class__.__name__.lower():
            weights = layer.get_weights()
            if weights:
                w = weights[0]
                print(f"    Layer {i}: {layer.name}")
                print(f"    Class: {layer.__class__.__name__}")
                print(f"    Kernel shape: {w.shape}")
                print(f"    Expected TF format: (kernel_h, kernel_w, in_channels, out_channels)")

                # Validate shape makes sense
                if len(w.shape) == 4:
                    h, w_dim, c_in, c_out = w.shape
                    print(f"    -> H={h}, W={w_dim}, In={c_in}, Out={c_out}")

                    # Check for common issues
                    if c_in > 10 and c_out > 100:
                        print(f"    [WARNING] Unusual shape - possible PyTorch weight format!")
                        print(f"    If deploying to Vitis, verify weight order matches (H,W,In,Out)")
            if i >= 2:  # Check first 3 conv layers only
                break

    # 3. Test forward pass
    print("\n[3] Forward Pass Test:")
    try:
        # Create dummy input
        if model.input_shape:
            input_shape = model.input_shape[1:]  # Remove batch dimension
            dummy_input = np.random.randn(1, *input_shape).astype(np.float32)
            output = model.predict(dummy_input, verbose=0)
            print(f"    Input shape: {dummy_input.shape}")
            print(f"    Output shape: {output.shape}")
            print(f"    Forward pass: OK")
        else:
            print("    [WARNING] Cannot determine input shape")
    except Exception as e:
        print(f"    Forward pass FAILED: {e}")

    # 4. Weight statistics
    print("\n[4] Weight Statistics:")
    total_params = 0
    for layer in model.layers:
        weights = layer.get_weights()
        if weights:
            for j, w in enumerate(weights):
                total_params += w.size
                if w.size < 100:  # Only show for small weights
                    print(f"    {layer.name}[{j}]: shape={w.shape}, "
                          f"min={w.min():.4f}, max={w.max():.4f}, mean={w.mean():.4f}")

    print(f"    Total trainable parameters: {total_params:,}")

    # 5. SaveModel export test
    print("\n[5] SavedModel Export Test:")
    save_path = "temp_validation_savedmodel"
    try:
        import shutil
        if os.path.exists(save_path):
            shutil.rmtree(save_path)
        import tensorflow as tf
        @tf.function
        def serving_fn(x):
            return model(x)
        tf.saved_model.save(
            model,
            save_path,
            signatures={'serving_default': serving_fn}
        )
        print(f"    Exported to: {save_path}")
        print(f"    Export: OK")

        # Cleanup
        shutil.rmtree(save_path)
        print(f"    Cleanup: OK")
    except Exception as e:
        print(f"    Export FAILED: {e}")

    print("\n" + "="*60)
    print("VALIDATION COMPLETE")
    print("="*60)

    return model


def main():
    parser = argparse.ArgumentParser(description="Validate model for Vitis AI")
    parser.add_argument(
        '--model',
        type=str,
        default='phaseB_retina_model.keras',
        help='Path to Keras model'
    )

    args = parser.parse_args()

    if not os.path.exists(args.model):
        print(f"[ERROR] Model file not found: {args.model}")
        return

    validate_model(args.model)


if __name__ == '__main__':
    tf.get_logger().setLevel('ERROR')
    main()

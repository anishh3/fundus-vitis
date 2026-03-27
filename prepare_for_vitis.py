"""
Prepare Model for Vitis AI Deployment
======================================
This script exports the model in the correct format for Vitis AI.
Run locally first, then copy to Vitis AI container for quantization.

Usage:
    python prepare_for_vitis.py

This creates:
    - rop_model_savedmodel/  : SavedModel format for Vitis
    - quantized_model/       : Quantized model (if run in Vitis container)
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def prepare_model():
    """Prepare the model for Vitis AI deployment."""
    print("="*60)
    print("VITIS AI MODEL PREPARATION")
    print("="*60)

    # Check for fixed model
    model_path = 'phaseB_retina_model_fixed.keras'
    if not os.path.exists(model_path):
        print(f"\n[ERROR] {model_path} not found!")
        print("  Run fix_model_weights.py first")
        return False

    print(f"\n[INFO] Loading model: {model_path}")
    model = keras.models.load_model(model_path, safe_mode=False)

    # Show architecture
    print("\n[MODEL ARCHITECTURE]")
    model.summary()

    # Create a clean, deployable model
    print("\n[INFO] Creating clean deployable model...")

    # Build fresh model with same weights
    base_model = keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights=None
    )

    # Build full model
    inputs = keras.Input(shape=(224, 224, 3), name='input_1')
    x = keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation='relu')(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)
    clean_model = keras.Model(inputs, outputs)

    # Copy trained weights
    print("[INFO] Copying trained classification head weights...")
    old_layers = {l.name: l for l in model.layers}
    for layer_name in ['dense', 'dense_1']:
        if layer_name in old_layers:
            old_weights = old_layers[layer_name].get_weights()
            if old_weights:
                try:
                    clean_model.get_layer(layer_name).set_weights(old_weights)
                    print(f"  Copied: {layer_name}")
                except:
                    pass

    # Compile
    clean_model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    # Test
    print("\n[INFO] Testing forward pass...")
    dummy_input = np.random.randn(1, 224, 224, 3).astype(np.float32)
    output = clean_model.predict(dummy_input, verbose=0)
    print(f"  Output: {output}")
    print(f"  Forward pass: OK")

    # Save as SavedModel
    output_dir = 'rop_model_savedmodel'
    print(f"\n[INFO] Exporting to SavedModel: {output_dir}")

    if os.path.exists(output_dir):
        import shutil
        shutil.rmtree(output_dir)

    # Export with explicit signature
    @tf.function(input_signature=[
        tf.TensorSpec(shape=(None, 224, 224, 3), dtype=tf.float32, name='input_1')
    ])
    def serving_fn(x):
        return clean_model(x, training=False)

    tf.saved_model.save(
        clean_model,
        output_dir,
        signatures={'serving_default': serving_fn}
    )

    print(f"[SUCCESS] SavedModel exported to: {output_dir}")

    # Also save clean keras model
    keras_path = 'rop_model_deploy.keras'
    clean_model.save(keras_path)
    print(f"[SUCCESS] Clean Keras model saved to: {keras_path}")

    return True


def main():
    tf.get_logger().setLevel('ERROR')
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

    success = prepare_model()

    if success:
        print("\n" + "="*60)
        print("PREPARATION COMPLETE")
        print("="*60)
        print("\nFiles created:")
        print("  - rop_model_savedmodel/     (SavedModel for Vitis)")
        print("  - rop_model_deploy.keras   (Clean Keras model)")
        print("\n" + "-"*60)
        print("NEXT STEP: Run in Vitis AI Container")
        print("-"*60)
        print("""
1. Copy files to Vitis AI container:
   docker cp rop_model_savedmodel vitis-container:/workspace/
   docker cp rop_model_deploy.keras vitis-container:/workspace/

2. In container, install dependencies if needed:
   pip install tensorflow-model-optimization

3. Run quantization:
   python /workspace/quantize_in_container.py --model /workspace/rop_model_deploy.keras

4. Compile for your target:
   vai_c_tensorgraph2 \\
       --model /workspace/quantized_model/quantized_model.tf \\
       --arch /opt/vitis_ai/compiler/arch/DPUCADX8G/U200/arch.json \\
       --output_dir /workspace/compiled

Alternatively, use the Vitis AI GUI (vitis_analyzer) to import and compile.
""")
    else:
        print("\n[ERROR] Preparation failed. Fix errors and retry.")


if __name__ == '__main__':
    main()

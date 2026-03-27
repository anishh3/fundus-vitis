"""
Rebuild Model for Vitis AI - Clean Architecture
================================================
Rebuilds the model from scratch with clean architecture for Vitis deployment.
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def rebuild_model():
    """
    Rebuild the ROP classification model with clean architecture.
    """
    print("[INFO] Rebuilding model from scratch...")

    # Load existing model to extract weights
    print("[INFO] Loading fixed model for weight extraction...")
    old_model = keras.models.load_model('phaseB_retina_model_fixed.keras', safe_mode=False)

    # Build fresh MobileNetV2 backbone with imagenet weights
    print("[INFO] Loading clean MobileNetV2 with ImageNet weights...")
    base_model = keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights='imagenet'
    )

    # Build full model
    print("[INFO] Building complete model architecture...")
    inputs = keras.Input(shape=(224, 224, 3), name='input_1')

    # Use MobileNetV2 preprocess (separated, not baked in)
    x = keras.applications.mobilenet_v2.preprocess_input(inputs)

    # Backbone
    x = base_model(x, training=False)

    # Classification head (copy structure from original)
    x = layers.GlobalAveragePooling2D(name='global_average_pooling2d')(x)
    x = layers.Dense(128, activation='relu', name='dense')(x)
    outputs = layers.Dense(1, activation='sigmoid', name='dense_1')(x)

    model = keras.Model(inputs, outputs)

    # Copy custom layer weights from old model
    print("[INFO] Copying trained weights from original model...")
    old_layers = {l.name: l for l in old_model.layers}

    # Copy dense layer weights
    for layer_name in ['dense', 'dense_1']:
        if layer_name in old_layers:
            old_weights = old_layers[layer_name].get_weights()
            if old_weights:
                try:
                    model.get_layer(layer_name).set_weights(old_weights)
                    print(f"  Copied: {layer_name}")
                except Exception as e:
                    print(f"  Warning copying {layer_name}: {e}")

    # Compile
    print("[INFO] Compiling model...")
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    # Test
    print("[INFO] Testing forward pass...")
    dummy_input = np.random.randn(1, 224, 224, 3).astype(np.float32)
    output = model.predict(dummy_input, verbose=0)
    print(f"  Output shape: {output.shape}")
    print(f"  Forward pass: OK")

    # Save clean model
    print("[INFO] Saving clean model...")
    model.save('rop_model_vitis_ready.keras')

    return model


def main():
    tf.get_logger().setLevel('ERROR')

    if not os.path.exists('phaseB_retina_model_fixed.keras'):
        print("[ERROR] phaseB_retina_model_fixed.keras not found!")
        print("  Run fix_model_weights.py first to create the fixed model.")
        return

    model = rebuild_model()

    print("\n" + "="*60)
    print("MODEL REBUILD COMPLETE")
    print("="*60)
    print("\nSaved: rop_model_vitis_ready.keras")
    print("\nThis model uses:")
    print("  - Clean MobileNetV2 backbone with ImageNet weights")
    print("  - Your trained classification head weights")
    print("\nNext step - run quantization:")
    print("  python quantize_model.py --model rop_model_vitis_ready.keras --skip_quantize")


if __name__ == '__main__':
    main()

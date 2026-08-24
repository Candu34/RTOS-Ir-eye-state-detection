import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

X = np.load("X_data.npy") / 255.0
X = np.expand_dims(X, axis=-1)
y = np.load("y_data.npy")

def build_multitask_model():
    input_layer = layers.Input(shape=(64, 64, 1))
    x = layers.Conv2D(16, (3, 3), activation='relu')(input_layer)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(32, (3, 3), activation='relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    flatten = layers.Flatten()(x)

    eye_branch = layers.Dense(16, activation='relu')(flatten)
    eye_out = layers.Dense(1, activation='sigmoid', name='eye_output')(eye_branch)

    mouth_branch = layers.Dense(16, activation='relu')(flatten)
    mouth_out = layers.Dense(1, activation='sigmoid', name='mouth_output')(mouth_branch)

    return models.Model(inputs=input_layer, outputs=[eye_out, mouth_out])

model = build_multitask_model()

model.compile(optimizer='adam',
              loss={'eye_output': 'binary_crossentropy', 'mouth_output': 'binary_crossentropy'},
              metrics={'eye_output': 'accuracy', 'mouth_output': 'accuracy'})

print("Starting training...")
model.fit(X, {'eye_output': y[:, 0], 'mouth_output': y[:, 1]}, epochs=10, batch_size=32)

print("Quantizing for STM32...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

with open("fatigue_model_quant.tflite", "wb") as f:
    f.write(tflite_model)

print(f"Success! Model size: {len(tflite_model)/1024:.2f} KB")
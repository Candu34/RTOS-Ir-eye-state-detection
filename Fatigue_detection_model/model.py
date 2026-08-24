import tensorflow as tf
from tensorflow.keras import layers, models

def build_multitask_model():
    
    input_layer = layers.Input(shape=(32, 32, 1))

    x = layers.Conv2D(16, (3, 3), activation='relu')(input_layer)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2, 2))(x)

    flatten = layers

    #Head 1: Eye State
    eye_branch = layers.Dense(32, activation='relu')(flatten)
    eye_out = layers.Dense(1, activation='sigmoid', name='eye_output')(eye_branch)

    # Head 2: Mouth State
    mouth_branch = layers.Dense(32, activation='relu')(flatten)
    mouth_out = layers.Dense(1, activation='sigmoid', name = 'mouth_output')(mouth_branch)

model = build_multitask_model()
model.compile(optimizer='adam',
              loss={'eye_output': 'binary_crossentropy', 'mouth_output': 'binary_crossentropy'},
                    metrics=['accuracy'])


model.summary()

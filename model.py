from tensorflow.keras import layers, Model, Input

def build_model():

    audio_input = Input(shape=(64, 128, 1))
    x = layers.Conv2D(16, (3,3), activation='relu', padding='same')(audio_input)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.Conv2D(32, (3,3), activation='relu', padding='same')(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(64, activation='relu')(x)

    accel_input = Input(shape=(300, 3))
    y = layers.Conv1D(32, 3, activation='relu', padding='same')(accel_input)
    y = layers.Bidirectional(layers.LSTM(64))(y)
    y = layers.Dense(64, activation='relu')(y)

    combined = layers.concatenate([x, y])
    z = layers.Dense(64, activation='relu')(combined)
    output = layers.Dense(3, activation='softmax')(z)

    model = Model(inputs=[audio_input, accel_input], outputs=output)

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model
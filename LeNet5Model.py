import tensorflow as tf
from tensorflow.keras import layers, models


# LeNet-5 Modeli
def lenet5_model():
    model = models.Sequential()

    # C1 Convolutional Layer
    model.add(layers.Conv2D(6, kernel_size=(5, 5), activation='relu', input_shape=(28, 28, 1)))

    # S2 Pooling Layer
    model.add(layers.AveragePooling2D(pool_size=(2, 2), strides=(2, 2)))

    # C3 Convolutional Layer
    model.add(layers.Conv2D(16, kernel_size=(5, 5), activation='relu'))

    # S4 Pooling Layer
    model.add(layers.AveragePooling2D(pool_size=(2, 2), strides=(2, 2)))

    # Flatten the CNN output to connect it with fully connected layers
    model.add(layers.Flatten())

    # C5 Fully Connected Layer
    model.add(layers.Dense(120, activation='relu'))

    # F6 Fully Connected Layer
    model.add(layers.Dense(84, activation='relu'))

    # Output Layer
    model.add(layers.Dense(10, activation='softmax'))  # 10 classes for MNIST

    return model


# Modeli oluştur
model = lenet5_model()

# Model özetini görüntüle
model.summary()

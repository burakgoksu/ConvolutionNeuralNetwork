import tensorflow as tf
from keras.src.optimizers import Adam
from tensorflow.keras import datasets, layers, models

# MNIST veri setini yükle
(train_images, train_labels), (test_images, test_labels) = datasets.mnist.load_data()

"""
Bu kod bloğu, MNIST veri setini uygun bir formata getirir. İki ana işlemi gerçekleştirir: görüntüleri normalize etme ve etiketleri kodlama (one-hot encoding).

Görüntü Normalizasyonu:
MNIST veri setindeki her piksel 0 ile 255 arasında bir değere sahiptir (gri tonlamalı resimler).
Bu kod, her bir pikselin değerini 0 ile 1 arasında bir değere normalize eder. Normalizasyon, öğrenme sürecini stabilize etmeye ve eğitim sürecini hızlandırmaya yardımcı olabilir.
astype('float32') ifadesi, veriyi ondalık sayı formatında tutar.
Bütün bu işlemler sonucunda, her bir piksel değeri 0 ile 1 arasında bir ondalık sayı olacaktır.

Etiketlerin Kodlanması (One-Hot Encoding):
MNIST veri setindeki etiketler, 0 ile 9 arasında değişen rakamlardan oluşur.
to_categorical fonksiyonu, bu etiketleri one-hot encoding yöntemiyle kodlar. Yani, her etiket bir dizi haline getirilir ve sadece doğru etiketi temsil eden indeks 1 olur, diğer indeksler 0 olur.
Örneğin, etiket 3 için [0, 0, 0, 1, 0, 0, 0, 0, 0, 0] olacaktır.
Bu işlemler, genellikle derin öğrenme modellerine veri setini uygun bir şekilde giriş olarak sağlamak için gerçekleştirilir. Modelin öğrenme sürecini iyileştirmeye ve genellikle daha hızlı bir şekilde eğitilmesine yardımcı olabilirler.

"""
# Veri setini uygun hale getir
train_images = train_images.reshape((60000, 28, 28, 1)).astype('float32') / 255
test_images = test_images.reshape((10000, 28, 28, 1)).astype('float32') / 255

train_labels = tf.keras.utils.to_categorical(train_labels)
test_labels = tf.keras.utils.to_categorical(test_labels)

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

optimizer = Adam(lr=0.001, beta_1=0.9, beta_2=0.999)



# Modeli derle
model.compile(optimizer=optimizer,
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Modeli eğit
model.fit(train_images, train_labels, epochs=10, batch_size=256, validation_data=(test_images, test_labels))

# Test veri seti üzerinde değerlendir
test_loss, test_acc = model.evaluate(test_images, test_labels)
print(f'Test Accuracy: {test_acc * 100:.2f}%')

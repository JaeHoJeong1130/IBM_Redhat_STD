import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense

# 1. 데이터 로드 및 전처리
(x_train, _), (x_test, _) = mnist.load_data() # 오토인코더는 비지도 학습이므로 y(레이블)는 사용하지 않습니다.

x_train = x_train.astype('float32') / 255.
x_test = x_test.astype('float32') / 255.

x_train = x_train.reshape((len(x_train), np.prod(x_train.shape[1:])))
x_test = x_test.reshape((len(x_test), np.prod(x_test.shape[1:])))

# 노이즈 추가
x_train_noised = x_train + np.random.normal(0, 0.1, size=x_train.shape)
x_test_noised = x_test + np.random.normal(0, 0.1, size=x_test.shape)

x_train_noised = np.clip(x_train_noised, a_min=0, a_max=1)
x_test_noised = np.clip(x_test_noised, 0, 1)


def autoencoder(hidden_layer_size):
    model = Sequential()
    model.add(Dense(units=hidden_layer_size, input_shape=(28*28,)))
    model.add(Dense(784, activation='sigmoid'))
    return model


print("===============================================")
model_32.compile(optimizer='adam', loss='binary_crossentropy')
model_32.fit(x_train_noised, x_train, epochs=20, batch_size=128, validation_split=0.2, verbose=0)

print("===============================================")
model_32.compile(optimizer='adam', loss='binary_crossentropy')
model_32.fit(x_train_noised, x_train, epochs=20, batch_size=128, validation_split=0.2, verbose=0)

print("===============================================")
model_64.compile(optimizer='adam', loss='binary_crossentropy')
model_64.fit(x_train_noised, x_train, epochs=20, batch_size=128, validation_split=0.2, verbose=0)

print("===============================================")
model_154.compile(optimizer='adam', loss='binary_crossentropy')
model_154.fit(x_train_noised, x_train, epochs=20, batch_size=128, validation_split=0.2, verbose=0)

print("===============================================")
model_331.compile(optimizer='adam', loss='binary_crossentropy')
model_331.fit(x_train_noised, x_train, epochs=20, batch_size=128, validation_split=0.2, verbose=0)

print("===============================================")
model_486.compile(optimizer='adam', loss='binary_crossentropy')
model_486.fit(x_train_noised, x_train, epochs=20, batch_size=128, validation_split=0.2, verbose=0)

print("===============================================")
model_713.compile(optimizer='adam', loss='binary_crossentropy')
model_713.fit(x_train_noised, x_train, epochs=20, batch_size=128, validation_split=0.2, verbose=0)

decoded_imgs_01 = model.predict(x_test_noised)
decoded_imgs_08 = model.predict(x_test_noised)
decoded_imgs_32 = model.predict(x_test_noised)
decoded_imgs_64 = model.predict(x_test_noised)
decoded_imgs_154 = model.predict(x_test_noised)
decoded_imgs_331 = model.predict(x_test_noised)
decoded_imgs_486 = model.predict(x_test_noised)
decoded_imgs_713 = model.predict(x_test_noised)

import matplotlib.pyplot as plt
import random
fig, axes = plt.subplots(9, 5, figsize=(15, 15))

# 이미지 5개 랜덤
random_images = random.sample(range(decoded_imgs_01.shape[0]), 5)
outputs = [x_test, decoded_imgs_01, decoded_imgs_08, decoded_imgs_32, decoded_imgs_64,
           decoded_imgs_154, decoded_imgs_331, decoded_imgs_486, decoded_imgs_713]


# 원본 이미지 맨위에 그리기
for row_num, row in enumerate(axes):
    for col_num, ax in enumerate(row):
        ax.imshow(outputs[row_num][random_images[col_num]].reshape(28, 28), smap='gray')
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
        
plt.show()

import numpy as np
import matplotlib.pyplot as plt
import random
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Model, Sequential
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


# [실습]
# 딥하게 구성
hidden_size = [128, 64, 31, 64, 128]
hidden_size = [64, 128, 256, 128, 64]
hidden_size = [128, 128, 128, 128, 128]

# 위 3개 비교 / 모래시계형, 다이아몬드형, 통나무형


def autoencoder(hidden_layer_size):
    model = Sequential()
    model.add(Dense(units=hidden_layer_size, input_shape=(28*28,)))
    model.add(Dense(784, activation='sigmoid'))
    return model
    
model_list = [1, 8, 32, 64, 154, 331, 486, 713]
outputs = []
outputs.append(x_test)

for i in model_list:
    print(f"=================== {i}개 시작 =====================")
    model = autoencoder(hidden_layer_size=i)
    model.compile(optimizee='adam', loss='binary_crossentropy')
    model.fit(x_train_noised, x_train, epochs=20, batch_size=128, verbose=0)
    
    decoded_imgs = model.predict(x_test_noised)
    outputs.append(decoded_imgs)


import matplotlib.pyplot as plt
fig, axes = plt.subplots(9, 5, figsize=(15, 15))

# 이미지 5개 랜덤
random_images = random.sample(range(decoded_imgs.shape[0]), 5)

# 원본 이미지 맨위에 그리기
for row_num, row in enumerate(axes):
    for col_num, ax in enumerate(row):
        ax.imshow(outputs[row_num][random_images[col_num]].reshape(28, 28), smap='gray')
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
        
plt.show()

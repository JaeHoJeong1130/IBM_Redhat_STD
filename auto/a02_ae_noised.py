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

print(x_train_noised.shape, x_test_noised.shape)
# 극히 일부만 제거됨
print(np.max(x_train), np.min(x_test))
print(np.max(x_train_noised), np.min(x_test_noised))

x_train_noised = np.clip(x_train_noised, a_min=0, a_max=1)
x_test_noised = np.clip(x_test_noised, 0, 1)

# print(np.max(x_train_noised), np.min(x_test_noised)) # 1.0, 0.0


# 2. 오토인코더 모델 구축
input_img = Input(shape=(784,))

# encoder = Dense(32, activation='relu')(input_img)
encoder = Dense(64, activation='relu')(input_img)
# encoder = Dense(128, activation='relu')(input_img)
# encoder = Dense(256, activation='relu')(input_img)

# 디코더(Decoder) 부분: 압축된 잠재 벡터를 다시 원본 이미지 차원으로 복원합니다.
# decoded = Dense(28*28, activation='linear')(encoder)
# decoded = Dense(28*28, activation='relu')(encoder)
decoded = Dense(28*28, activation='sigmoid')(encoder)
# decoded = Dense(28*28, activation='tanh')(encoder)

autoencoder = Model(input_img, decoded)

# 3. 모델 컴파일 및 훈련
autoencoder.compile(optimizer='adam', loss='binary_crossentropy')

# 모델 훈련
autoencoder.fit(x_train, x_train,
                epochs=30,
                batch_size=128,
                shuffle=True,
                validation_data=(x_test, x_test)) # 검증 데이터로 x_test 사용

# 4. 결과 확인 (이미지 복원)
decoded_imgs = autoencoder.predict(x_test)

# 5. 원본 이미지와 복원된 이미지 시각화
n = 10  # 표시할 이미지 개수
plt.figure(figsize=(20, 4))
for i in range(n):
    # 원본 이미지 표시
    ax = plt.subplot(2, n, i + 1)
    plt.imshow(x_test[i].reshape(28, 28))
    plt.gray()
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)

    # 복원된 이미지 표시
    ax = plt.subplot(2, n, i + 1 + n)
    plt.imshow(decoded_imgs[i].reshape(28, 28))
    plt.gray()
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)
plt.show()

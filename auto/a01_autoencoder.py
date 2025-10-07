import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense

# 1. 데이터 로드 및 전처리
# MNIST 데이터셋을 로드합니다.
(x_train, _), (x_test, _) = mnist.load_data() # 오토인코더는 비지도 학습이므로 y(레이블)는 사용하지 않습니다.

# 데이터 정규화 및 형태 변경
# 픽셀 값을 0~255에서 0~1 사이로 정규화합니다.
# Sigmoid 활성화 함수와 binary_crossentropy 손실 함수를 사용하기 위해 필수적입니다.
x_train = x_train.astype('float32') / 255.
x_test = x_test.astype('float32') / 255.

# 28x28 형태의 2D 이미지를 784 크기의 1D 벡터로 변환합니다.
# Dense 레이어에 입력으로 넣기 위함입니다.
x_train = x_train.reshape((len(x_train), np.prod(x_train.shape[1:])))
x_test = x_test.reshape((len(x_test), np.prod(x_test.shape[1:])))

print(x_train.shape) # (60000, 784)
print(x_test.shape)  # (10000, 784)

# 2. 오토인코더 모델 구축
# 입력 레이어: 784차원의 벡터를 입력으로 받습니다.
input_img = Input(shape=(784,))

# 인코더(Encoder) 부분: 입력 이미지를 저차원의 잠재 벡터(latent vector)로 압축합니다.
# 784차원 -> 64차원으로 압축
# encoder = Dense(32, activation='relu')(input_img)
encoder = Dense(64, activation='relu')(input_img)
# encoder = Dense(128, activation='relu')(input_img)
# encoder = Dense(256, activation='relu')(input_img)

# 디코더(Decoder) 부분: 압축된 잠재 벡터를 다시 원본 이미지 차원으로 복원합니다.
# 64차원 -> 784차원으로 복원
# 활성화 함수로 'sigmoid'를 사용하여 출력 값을 0과 1 사이로 만듭니다.
# decoded = Dense(28*28, activation='linear')(encoder)
# decoded = Dense(28*28, activation='relu')(encoder)
decoded = Dense(28*28, activation='sigmoid')(encoder)
# decoded = Dense(28*28, activation='tanh')(encoder)

# 오토인코더 모델 정의
# 입력과 출력을 연결하여 전체 모델을 생성합니다.
autoencoder = Model(input_img, decoded)

# 3. 모델 컴파일 및 훈련
# 손실 함수(loss function)로 'binary_crossentropy'를 사용합니다.
# 입력 이미지의 각 픽셀을 0 또는 1의 값을 가지는 확률 변수로 보고, 원본과 복원된 이미지의 차이를 계산합니다.
# 'mse'(평균 제곱 오차)도 많이 사용됩니다.
autoencoder.compile(optimizer='adam', loss='binary_crossentropy')

# 모델 훈련
# 입력(x)과 목표(y) 모두 x_train을 사용합니다.
# 자기 자신을 복원하는 것을 목표로 학습하기 때문입니다.
autoencoder.fit(x_train, x_train,
                epochs=30,
                batch_size=128,
                shuffle=True,
                validation_data=(x_test, x_test)) # 검증 데이터로 x_test 사용

# 4. 결과 확인 (이미지 복원)
# 훈련된 오토인코더를 사용하여 테스트 이미지를 예측(복원)합니다.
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

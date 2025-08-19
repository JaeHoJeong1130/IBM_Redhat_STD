import tensorflow as tf
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np

# 재현성을 위해 랜덤 시드 설정
tf.compat.v1.random.set_random_seed(999)

# TensorFlow 1.x 코드를 2.x 환경에서 실행하기 위한 설정
tf.compat.v1.disable_eager_execution()

## 1. 데이터 준비 및 전처리
# 데이터 로드
x_data, y_data_raw = fetch_california_housing(return_X_y=True)

# 훈련 데이터와 테스트 데이터 분할
x_train_raw, x_test_raw, y_train_raw, y_test_raw = train_test_split(
    x_data, y_data_raw, test_size=0.2, random_state=42
)

# y 데이터의 형태를 (샘플 수,)에서 (샘플 수, 1)로 변경
y_train = y_train_raw.reshape(-1, 1)
y_test = y_test_raw.reshape(-1, 1)

# 데이터 스케일링 (중요!)
# 각 피처(컬럼)의 단위와 범위가 다르므로 스케일을 맞춰주는 것이 좋습니다.
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train_raw)
x_test = scaler.transform(x_test_raw)

# 데이터의 피처(특성) 개수 확인
n_features = x_train.shape[1] # 캘리포니아 데이터셋은 8개의 피처를 가집니다.
print(f"Number of features: {n_features}")

## 2. 모델의 입력을 위한 Placeholder 및 변수 정의
# x (입력 데이터): 피처가 8개이므로 shape=[None, 8]
x = tf.compat.v1.placeholder(tf.float32, shape=[None, n_features])
# y (정답 데이터): 출력(집 값)은 1개이므로 shape=[None, 1]
y = tf.compat.v1.placeholder(tf.float32, shape=[None, 1])

# w (가중치): 입력 피처 8개를 받아 출력 1개를 만들어야 하므로 shape=[8, 1]
w = tf.compat.v1.Variable(tf.compat.v1.random_normal([n_features, 1]), name='weights')
# b (편향): 출력 1개에 대한 편향이므로 shape=[1]
b = tf.compat.v1.Variable(tf.compat.v1.random_normal([1]), name='bias')

## 3. 모델 구성 (가설 정의)
hypothesis = tf.compat.v1.matmul(x, w) + b

## 4. 컴파일 및 훈련 준비
loss = tf.reduce_mean(tf.square(hypothesis - y))  # MSE (평균 제곱 오차)
# 일반적으로 성능이 더 좋은 AdamOptimizer를 사용
optimizer = tf.compat.v1.train.AdamOptimizer(learning_rate=0.01) # 학습률 조정
train = optimizer.minimize(loss)

## 5. 훈련 실행
with tf.compat.v1.Session() as sess:
    sess.run(tf.compat.v1.global_variables_initializer())

    epochs = 501  # 데이터셋이 크므로 에포크를 늘려 학습
    for step in range(epochs):
        # 훈련 데이터(x_train, y_train)를 feed_dict를 통해 주입
        cost_val, _ = sess.run([loss, train], feed_dict={x: x_train, y: y_train})

        if step % 50 == 0:
            print(f"Step: {step:4d}, Loss: {cost_val:.4f}")

    # 6. 훈련된 모델로 테스트 데이터 평가
    test_loss = sess.run(loss, feed_dict={x: x_test, y: y_test})
    print("\nTraining finished.")
    print(f"Test Set MSE: {test_loss:.4f}")

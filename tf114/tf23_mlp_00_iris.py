# 10개 만들기

import tensorflow as tf
import numpy as np
from sklearn.datasets import load_iris
from sklearn.preprocessing import OneHotEncoder

# TensorFlow 1.x 호환 모드 설정
tf.compat.v1.disable_eager_execution()
tf.compat.v1.random.set_random_seed(999)

# 1. 데이터 로드 및 전처리
iris = load_iris()
x_data = iris.data
y_data = iris.target.reshape(-1, 1) # (150,) -> (150, 1)

# y 데이터를 원-핫 인코딩으로 변환
# 예: 0 -> [1, 0, 0], 1 -> [0, 1, 0], 2 -> [0, 0, 1]
encoder = OneHotEncoder(sparse_output=False)
y_data = encoder.fit_transform(y_data)

# print(x_data.shape, y_data.shape) # (150, 4) (150, 3)

# 2. 모델 구성
drop_rate = 0.25

# Iris 데이터는 특성이 4개, 클래스가 3개입니다.
x = tf.compat.v1.placeholder(tf.float32, shape=[None, 4])
y = tf.compat.v1.placeholder(tf.float32, shape=[None, 3])

# Layer 1
# 입력 특성이 4개이므로 [4, 16]으로 설정
w1 = tf.compat.v1.Variable(tf.random.normal([4, 16]), name='weights1')
b1 = tf.compat.v1.Variable(tf.zeros([16]), name='bias1')
layer1 = tf.nn.relu(tf.matmul(x, w1) + b1)
layer1 = tf.nn.dropout(layer1, rate=drop_rate)

# Layer 2
w2 = tf.compat.v1.Variable(tf.random.normal([16, 32]), name='weights2')
b2 = tf.compat.v1.Variable(tf.zeros([32]), name='bias2')
layer2 = tf.nn.relu(tf.matmul(layer1, w2) + b2)
layer2 = tf.nn.dropout(layer2, rate=drop_rate)

# Output Layer
# 출력 클래스가 3개이므로 [32, 3]으로 설정
w3 = tf.compat.v1.Variable(tf.random.normal([32, 3]), name='weights3')
b3 = tf.compat.v1.Variable(tf.zeros([3]), name='bias3')

# 다중 분류이므로 마지막 활성화 함수는 softmax를 사용합니다.
# softmax에 넣기 전의 값을 logits라고 합니다.
logits = tf.matmul(layer2, w3) + b3
hypothesis = tf.nn.softmax(logits)


# 3-1. 컴파일
# 다중 분류 손실 함수
loss = tf.reduce_mean(tf.compat.v1.nn.softmax_cross_entropy_with_logits_v2(logits=logits, labels=y))

# learning_rate를 조금 더 크게 조정하여 학습 효율을 높입니다.
optimizer = tf.compat.v1.train.AdamOptimizer(learning_rate=0.01)
train = optimizer.minimize(loss)

sess = tf.compat.v1.Session()
sess.run(tf.compat.v1.global_variables_initializer())

# 3-2. 훈련
epochs = 501
for step in range(epochs):
    cost_val, _ = sess.run([loss, train],
                             feed_dict={x: x_data, y: y_data})
    if step % 50 == 0:
        print(step, 'loss :', cost_val)
        
# 4. 평가, 예측
predicted = tf.argmax(hypothesis, 1)
correct_prediction = tf.equal(predicted, tf.argmax(y, 1))
accuracy = tf.reduce_mean(tf.cast(correct_prediction, tf.float32))

# 정확도 출력
acc = sess.run(accuracy, feed_dict={x: x_data, y: y_data})
print("\nAccuracy:", acc)

# 예측 결과 확인 (첫 5개 데이터)
pred_val = sess.run(predicted, feed_dict={x: x_data[:5]})
y_val = np.argmax(y_data[:5], axis=1)

print("\n실제값 (첫 5개):", y_val)
print("예측값 (첫 5개):", pred_val)

sess.close()

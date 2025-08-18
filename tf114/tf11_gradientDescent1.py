
import tensorflow as tf
tf.random.set_random_seed(7777)

x_data = [1, 2, 3, 4, 5]
y_data = [3, 5, 7, 9, 11]

x = tf.compat.v1.placeholder(tf.float32, shape=[None])
y = tf.compat.v1.placeholder(tf.float32, shape=[None])

w = tf.Variable(tf.random_normal([1]), dtype=tf.float32)
b = tf.Variable(0, dtype=tf.float32)

x_test_data = [6, 7, 8]
x_test = tf.compat.v1.placeholder(tf.float32, shape=[None])

# 2 모델 구성
hypothesis = x * w + b

# 3-1 컴파일
loss = tf.reduce_mean(tf.square(hypothesis - y)) # mse

# optimizer = tf.compat.v1.train.GradientDescentOptimizer(learning_rate=0.01)
# train = optimizer.minimize(loss)

# loss = (hypothesis - y)**2 = (x * w - y)**2
# loss를 w로 미분 = 2 * (x * w - y) * x
lr = 0.02
gradient = tf.reduce_mean((x*w - y)*x)
descent = w - lr * gradient
train = w.assign(descent)

# 3-2 훈련
loss_val_list = []
w_val_list = []

with tf.compat.v1.Session() as sess:
    sess.run(tf.compat.v1.global_variables_initializer())
    epochs = 1001
    for step in range(epochs):
        _, loss_val, w_val, b_val = sess.run([train, loss, w, b],
        feed_dict={x:x_data, y:y_data})
        
        if step % 100 == 0:
            print(step, loss_val, w_val, b_val)
            
        loss_val_list.append(loss_val)
        w_val_list.append(w_val)
    
    print("=============predict===============")
    y_predict = x_test * w_val + b_val
    print("[6, 7, 8] 결과 : ", sess.run(y_predict, feed_dict={x_test:x_test_data}))
    
    # R2, MAE 계산을 위해 훈련 데이터에 대한 최종 예측 수행
    final_y_predict_on_train = sess.run(hypothesis, feed_dict={x: x_data})
    
################### [실습] mae 만들기 #####################
from sklearn.metrics import r2_score, mean_absolute_error

r2 = r2_score(y_data, final_y_predict_on_train)
mae = mean_absolute_error(y_data, final_y_predict_on_train)

print('r2_score : ', r2)
print('mae : ', mae)

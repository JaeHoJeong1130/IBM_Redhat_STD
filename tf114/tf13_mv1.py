
import tensorflow as tf
tf.random.set_random_seed(7777)

x1_data = [73., 93., 89., 96., 73.]
x2_data = [80., 88., 91., 98., 66.]
x3_data = [75., 93., 90., 100., 70.]
y_data = [152., 185., 180., 196., 142.]

x1 = tf.compat.v1.placeholder(tf.float32, shape=[None])
x2 = tf.compat.v1.placeholder(tf.float32, shape=[None])
x3 = tf.compat.v1.placeholder(tf.float32, shape=[None])
y = tf.compat.v1.placeholder(tf.float32, shape=[None])

w1 = tf.compat.v1.Variable(tf.compat.v1.random_normal([1]))
w2 = tf.compat.v1.Variable(tf.compat.v1.random_normal([1]))
w3 = tf.compat.v1.Variable(tf.compat.v1.random_normal([1]))
b = tf.compat.v1.Variable([0], dtype=tf.float32, name='bias')

x_test_data = [6, 7, 8]
x_test = tf.compat.v1.placeholder(tf.float32, shape=[None])

# 2 모델 구성
hypothesis = x1 * w1 + x2 * w2 + x3 * w3 + b

# 3-1 컴파일
loss = tf.reduce_mean(tf.square(hypothesis - y)) # mse

optimizer = tf.compat.v1.train.GradientDescentOptimizer(learning_rate=0.01)
train = optimizer.minimize(loss)

sess = tf.compat.v1.Session()
sess.run(tf.compat.v1.global_variables_initializer())

# 3-2 훈련
loss_val_list = []
w_val_list = []

epochs=201
for step in range(epochs):
    cost_val, _ = sess.run([loss, train],
                           feed_dict={x1:x1_data, x2:x2_data, x3:x3_data, y:y_data})
    print(step, '\t', cost_val)



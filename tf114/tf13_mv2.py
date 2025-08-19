
import tensorflow as tf
tf.random.set_random_seed(7777)

# x1_data = [73., 93., 89., 96., 73.]
# x2_data = [80., 88., 91., 98., 66.]
# x3_data = [75., 93., 90., 100., 70.]
# y_data = [152., 185., 180., 196., 142.]

x_data = [[77., 93., 65.],
          [92., 98., 11.],
          [89., 31., 33.],
          [99., 33., 100.],
          [73., 66., 70.]] # (5, 3)
y_data = [[152.], [185.], [180.], [196.], [142.]] # (5, 1)

x = tf.compat.v1.placeholder(tf.float32, shape=[None, 3])
y = tf.compat.v1.placeholder(tf.float32, shape=[None, 1])

w = tf.compat.v1.Variable(tf.compat.v1.random_normal([3, 1], name='weights'))
b = tf.compat.v1.Variable(tf.compat.v1.random_normal([1], name='bias'))

# 2 모델 구성
# hypothesis = x * w + b
hypothesis = tf.compat.v1.matmul(x, w) + b

# 3-1 컴파일
loss = tf.reduce_mean(tf.square(hypothesis - y)) # mse

optimizer = tf.compat.v1.train.GradientDescentOptimizer(learning_rate=0.1)
train = optimizer.minimize(loss)

sess = tf.compat.v1.Session()
sess.run(tf.compat.v1.global_variables_initializer())

# 3-2 훈련
loss_val_list = []
w_val_list = []

epochs=201
for step in range(epochs):
    cost_val, _ = sess.run([loss, train],
                           feed_dict={x:x_data, y:y_data})
    print(step, '\t', cost_val)



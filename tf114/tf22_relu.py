import tensorflow as tf
tf.compat.v1.random.set_random_seed(999)

# 1.
x_data = [[0, 0], [0, 1], [1, 0], [1, 1]]
y_data = [[0], [1], [1], [0]]

# 2.
drop_rate = 0.25

x = tf.compat.v1.placeholder(tf.float32, shape=[None, 2])
y = tf.compat.v1.placeholder(tf.float32, shape=[None, 1])

w1 = tf.compat.v1.Variable(tf.random_normal([2, 3]), name='weights1')
b1 = tf.compat.v1.Variable(tf.zeros([3]), name='bias1')
################################# relu #####################################
layer1 = tf.nn.relu(tf.matmul(x, w1) + b1) # (N, 3)
################################# relu #####################################

layer2 = tf.nn.dropout(layer1, rate=drop_rate)

w2 = tf.compat.v1.Variable(tf.random_normal([3, 4]), name='weights2')
b2 = tf.compat.v1.Variable(tf.zeros([4]), name='bias2')

layer2 = tf.matmul(layer1, w2) + b2
layer2 = tf.nn.dropout(layer2, rate=drop_rate)

w3 = tf.compat.v1.Variable(tf.random_normal([4, 1]), name='weights3')
b3 = tf.compat.v1.Variable(tf.zeros([1]), name='bias3')

hypothesis = tf.compat.v1.sigmoid(tf.matmul(layer2, w3) + b3)


# 3-1
loss = -tf.reduce_mean(y * tf.log(hypothesis) + (1-y) * tf.log(1-hypothesis))

optimizer = tf.compat.v1.train.GradientDescentOptimizer(learning_rate=1e-3)
train = optimizer.minimize(loss)

sess = tf.compat.v1.Session()
sess.run(tf.compat.v1.global_variables_initializer())

# 3-2
epochs = 101
for step in range(epochs):
    cost_val, _ = sess.run([loss, train],
                                         feed_dict={x:x_data, y:y_data})
    if step % 20 == 0:
        print(step, 'loss :', cost_val)
        
# 4


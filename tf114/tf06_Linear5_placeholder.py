import tensorflow as tf

tf.random.set_random_seed(333)

# 1. 데이터
x = tf.placeholder(tf.float32, shape=[None])

w = tf.Variable(tf.random_normal([1]), dytpe=tf.float32)
b = tf.Variable(tf.random_normal([1]), dytpe=tf.float32)

# 2. 모델구성
hypothesis = x * w + b

# 3-1 컴파일
loss = tf.reduce_mean(tf.square(hypothesis - y))


with tf.compat.v1.Session() as sess:
    sess.run(tf.global_variables_initializer())
    
    epochs = 100
    for step in range(epochs):
        _, loss_val, w_val, b_val = sess.run([train, loss, w, b],
                                             feed_dict={x:[1, 2, 3, 4, 5], y:[4, 6, 8, 10, 12]})
        if step % 10 == 0:
            

import tensorflow as tf
print(tf.__version__)

# 텐서플로 설치 오류시 - 250829 현재
# pip install protobuf==3.20
# pip install numpy==1.16

hello = tf.constant("hello world")
print(hello)

sess = tf.Session()
print(sess.run(hello))


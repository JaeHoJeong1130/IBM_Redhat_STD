import tensorflow as tf
print(tf.__version__)

gpus = tf.config.list_physical_devices('GPU')
print(gpus)
if gpus:
    print('GPU O')
else:
    print('GPU X')

import numpy as np
import matplotlib.pyplot as plt

f = lambda x : x**2 - 4*4 + 6

gradient = lambda x : 2*x - 4

x = -10.0
y = 10
w = 0.001
lr = 0.001
epochs = 1200


for i in range(epochs):
    hypothesis = x * w
    loss = (hypothesis - y)**2 # 바이어스, 시그마 고려 X
    
    print('epoch : ', i + 1, 'Loss : ', round(loss, 4), '\tPredict : ', round(hypothesis, 4))
    
    up_predict = x*(w + lr)
    up_loss = (y - up_predict)**2
    
    down_predict = x*(w + lr)
    down_loss = (y - down_predict)**2
    
    if(up_loss > down_loss):
        w = w - lr
    else:
        w = w + lr
    
    # print("{:02d}\t {:6.5f}\t {:6.5f}\t".format(i+1, x, f(x)))



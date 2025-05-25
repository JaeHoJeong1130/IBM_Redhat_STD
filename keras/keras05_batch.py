from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import numpy as np

# data
x = np.array([1, 2, 3, 4, 5, 6])
y = np.array([1, 2, 3, 5, 4, 6])

# model struct
model = Sequential()
model.add(Dense(32, input_dim = 1))
model.add(Dense(64))
model.add(Dense(32))
model.add(Dense(32))
model.add(Dense(1))

# # compile, training
# myEpochs = 100
# model.compile(loss = 'mse', optimizer = 'adam')
# model.fit(x, y, epochs = myEpochs, batch_size = 1)

# # eval, pred
# loss = model.evaluate(x, y)
# result = model.predict([7])

# print('epochs : ', myEpochs)
# print('loss : ', loss)
# print('result : ', result)

model.compile(loss='mse', optimizer='adam')

num = 0.3238117
loss = float('inf')
epoch_count = 0

while loss > num:
    epoch_count += 100
    model.fit(x, y, epochs=100, batch_size=1)
    loss = model.evaluate(x, y)
    print(f"Epochs: {epoch_count}, Loss: {loss:.4f}")

# 최종 예측값
result = model.predict([7])
print("Final Loss:", loss)
print("Predicted Result:", result)


# Epochs: 10000, Loss: 0.3238
# 1/1 [==============================] - 0s 60ms/step
# Final Loss: 0.32381001114845276
# Predicted Result: [[6.798481]]

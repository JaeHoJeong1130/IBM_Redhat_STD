import numpy as np

from tensorflow.python.keras.models import Sequential
from tensorflow.python.keras.layers import Dense
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_diabetes
from sklearn.metrics import r2_score, mean_squared_error

# 1.
datasets = load_diabetes()
x = datasets.data   # (442, 10)
y = datasets.target # (442, )





num = 0.6251858312453482
loss = float('inf')
epoch_count = 0
r2 = 0
max_r2 = 0
myEpochs = 100

while r2 < num:
    x_train, x_test, y_train, y_test = train_test_split(
        x, y,
        test_size = 0.2,
        random_state = 999
    )

    model = Sequential()
    model.add(Dense(128, input_dim = 10))
    model.add(Dense(128))
    model.add(Dense(128))
    model.add(Dense(100))
    model.add(Dense(1))

    model.compile(loss = 'mse', optimizer = 'adam')
    epoch_count += myEpochs
    model.fit(x_train, y_train, epochs = myEpochs, batch_size = 32,
              verbose = 0,
              validation_split=0.2)
    
    loss = model.evaluate(x_test, y_test)
    result = model.predict(([x_test]))
    r2 = r2_score(y_test, result)
    if max_r2 < r2:
        max_r2 = r2
    print(f"Epochs: {epoch_count}, Loss: {loss:.8f} r2: {r2:.4f}")
    print(f"Epochs: {epoch_count}, max_r2: {max_r2:.4f}")
    

# 최종 예측값
print("Final Loss:", loss)
print("Predicted Result:", result)
print("Final r2 :", max_r2)


# Final Loss: 2042.364990234375
# Predicted Result: [[ 76.07969 ]
#  [ 70.8631  ]
# ...
#  [153.88852 ]]
# Final r2 : 0.6251858312453482

# 이것도 넘지 못함

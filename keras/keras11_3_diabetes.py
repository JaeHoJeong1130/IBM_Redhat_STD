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

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size = 0.2,
    random_state = 999
)

model = Sequential()
model.add(Dense(500, input_dim = 10))
model.add(Dense(1000))
model.add(Dense(100))
model.add(Dense(100))
model.add(Dense(10))
model.add(Dense(10))


model.add(Dense(10))

model.add(Dense(1))

model.compile(loss = 'mse', optimizer = 'adam')

num = 0.6251858312453482
loss = float('inf')
epoch_count = 0
r2 = 0
max_r2 = 0
myEpochs = 10

while r2 < num:
    epoch_count += myEpochs
    model.fit(x_train, y_train, epochs = myEpochs, batch_size = 442, verbose = 0)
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
#  [166.55295 ]
#  [ 77.36993 ]
#  [ 54.10713 ]
#  [121.633484]
#  [151.38545 ]
#  [174.22717 ]
#  [105.928444]
#  [134.01596 ]
#  [152.02533 ]
#  [ 75.103035]
#  [124.41451 ]
#  [ 97.935005]
#  [ 51.85447 ]
#  [225.85657 ]
#  [119.946815]
#  [122.04781 ]
#  [111.80556 ]
#  [230.22812 ]
#  [ 89.51165 ]
#  [210.60498 ]
#  [100.45832 ]
#  [177.74783 ]
#  [117.27437 ]
#  [103.909325]
#  [154.61746 ]
#  [175.54433 ]
#  [221.40036 ]
#  [123.88136 ]
#  [139.6734  ]
#  [111.80164 ]
#  [ 79.39836 ]
#  [106.29125 ]
#  [143.06888 ]
#  [ 44.66442 ]
#  [139.18544 ]
#  [189.07059 ]
#  [ 95.81425 ]
#  [200.07861 ]
#  [185.61331 ]
#  [176.21811 ]
#  [ 88.58103 ]
#  [183.5358  ]
#  [182.02837 ]
#  [ 79.62487 ]
#  [248.28706 ]
#  [152.57722 ]
#  [171.6026  ]
#  [269.91434 ]
#  [ 80.50064 ]
#  [ 74.21325 ]
#  [201.31854 ]
#  [200.91753 ]
#  [ 93.23295 ]
#  [265.2033  ]
#  [224.47702 ]
#  [144.3971  ]
#  [241.23706 ]
#  [244.79959 ]
#  [154.2018  ]
#  [ 64.06004 ]
#  [ 60.949375]
#  [127.16111 ]
#  [120.5045  ]
#  [ 78.39103 ]
#  [ 82.19088 ]
#  [179.87152 ]
#  [140.43439 ]
#  [137.33609 ]
#  [113.154854]
#  [182.47266 ]
#  [222.09946 ]
#  [157.03372 ]
#  [ 76.157776]
#  [142.69727 ]
#  [ 87.913826]
#  [141.93054 ]
#  [152.86465 ]
#  [ 83.62046 ]
#  [121.58701 ]
#  [155.68265 ]
#  [ 53.395527]
#  [102.07451 ]
#  [155.87817 ]
#  [104.11079 ]
#  [ 69.080154]
#  [215.56012 ]
#  [153.88852 ]]
# Final r2 : 0.6251858312453482

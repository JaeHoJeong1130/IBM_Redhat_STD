import matplotlib
matplotlib.use('TkAgg') # 👈 이 코드를 최상단에 추가하세요!
import numpy as np
import matplotlib.pyplot as plt

x = np.arange(-5, 5, 0.1)

y = np.tanh(x)

plt.plot(x, y)
plt.grid()
plt.show()

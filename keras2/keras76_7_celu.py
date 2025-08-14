import numpy as np
import matplotlib.pyplot as plt

x = np.arange(-5, 5, 0.1)

alpha = 1.67326324235
lmbda = 1.0507009873554805

def selu(x, alpha, lmbda):
    return lmbda * ((x>0) * x + (x<=0) * (alpha * (np.exp(x) - 1)))

# elu = lambda x, alpha : (x>0) * x + (x<0) * (alpha * (np.exp(x) - 1))

y = selu(x, 1.67, 1.05)

plt.plot(x, y)
plt.grid()
plt.show()


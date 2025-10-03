import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

plt.rcParams['font.family'] = 'Malgun Gothic'

np.random.seed(777)
x = 2 * np.random.rand(100, 1) - 1
print(np.min(x), np.max(x))

y = 3 * x**2 + 2*x + 1 + np.random.randn(100, 1)

pf = PolynomialFeatures(degree=2, include_bias=False,)
x_pf = pf.fit_transform(x)

model = LinearRegression()
model2 = LinearRegression()

model.fit(x, y)
model2.fit(x_pf, y)

x_test = np.linspace(-1, 1, 100).reshape(-1, 1)
x_test_pf = pf.transform(x_test)
y_plot = model.predict(x_test)
y_plot_pf = model2.predict(x_test_pf)
plt.plot(x_test, y_plot, color='red', label='기냥')
plt.plot(x_test, y_plot_pf, color='green', label='Poly')

plt.legend()
plt.grid()
plt.show()


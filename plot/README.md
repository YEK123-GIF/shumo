# scienceplots库

```
import numpy as np
import matplotlib.pyplot as plt
import scienceplots

plt.style.use(["science"]) # 统一matplotlib画图的整体风格

x = np.linspace(0, 10, 200)
y = np.sin(x)

fig, ax = plt.subplots()

ax.plot(x, y, label=r"$y=\sin(x)$")
ax.set_xlabel(r"$x$")
ax.set_ylabel(r"$y$")
ax.legend()

plt.show()

```





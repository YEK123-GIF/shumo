import numpy as np
import matplotlib.pyplot as plt
import scienceplots

plt.style.use([
    "science",
    "nature"
])

x = np.linspace(0, 10, 200)
y = np.sin(x)

fig, ax = plt.subplots()

ax.plot(x, y, label=r"$y=\sin(x)$") # $...$表示按数学公式排版 而不是普通文字
ax.set_xlabel(r"$x$")
ax.set_ylabel(r"$y$")
ax.legend()

plt.show()
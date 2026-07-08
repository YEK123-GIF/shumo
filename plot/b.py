import numpy as np
import matplotlib.pyplot as plt
import scienceplots 

# 参数 t
t = np.linspace(0, 8 * np.pi, 1000)

# 半径随 t 增大
r = t

# 极坐标转直角坐标
x = r * np.cos(t)
y = r * np.sin(t)

fig, ax = plt.subplots(figsize=(6, 6))

# 核心：将左、下边框移动到数据坐标 0 的位置
ax.spines["left"].set_position(("data", 0))
ax.spines["bottom"].set_position(("data", 0))

# 隐藏上、右边框
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# 设置对称坐标范围，保证原点在画布视觉中心
ax.set_xlim(-5, 5)
ax.set_ylim(-5, 5)


plt.style.use([
    "science",
    "nature"
])

plt.plot(x, y)

plt.axis("equal")  # 保证 x、y 比例一致
plt.xlabel("x")
plt.ylabel("y")
plt.title("Spiral Line")

plt.savefig("spiral_line.png")  
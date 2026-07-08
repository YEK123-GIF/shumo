import numpy as np
import matplotlib.pyplot as plt

# 1. 设置网格
h = 0.1
x1_values = np.arange(0, 5 + h, h)
x2_values = np.arange(0, 5 + h, h)

solutions = []
objectives = []

# 2. 枚举所有网格点
for x1 in x1_values:
    for x2 in x2_values:

        # 3. 检查约束
        if x1 + x2 <= 5:

            # 4. 计算目标函数
            f1 = x1**2 + x2**2
            f2 = (x1 - 5)**2 + (x2 - 5)**2

            solutions.append([x1, x2])
            objectives.append([f1, f2])

solutions = np.array(solutions)
objectives = np.array(objectives)

# 5. 帕累托筛选
n = len(objectives)
is_pareto = np.ones(n, dtype=bool)

for i in range(n):
    for j in range(n):
        if i == j:
            continue

        # 判断 j 是否支配 i
        if np.all(objectives[j] <= objectives[i]) and np.any(objectives[j] < objectives[i]):
            is_pareto[i] = False
            break

pareto_solutions = solutions[is_pareto]
pareto_objectives = objectives[is_pareto]

print("帕累托解数量:", len(pareto_solutions))
print("帕累托解:")
print(pareto_solutions)

# 6. 画目标空间中的帕累托前沿
plt.figure(figsize=(6, 5))
plt.scatter(objectives[:, 0], objectives[:, 1], s=10, label="All feasible grid points")
plt.scatter(pareto_objectives[:, 0], pareto_objectives[:, 1], s=30, label="Pareto front")
plt.xlabel("f1")
plt.ylabel("f2")
plt.legend()
plt.grid(True)
plt.show()
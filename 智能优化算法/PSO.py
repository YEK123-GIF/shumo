import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def rastrigin(X, A=10.0):

    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[None, :]
    D = X.shape[1]
    return A * D + np.sum(X**2 - A * np.cos(2 * np.pi * X), axis=1)

def f(X):
    """目标函数"""
    A = 10
    return A * X.shape[1] + np.sum(X**2 - A * np.cos(2 * np.pi * X), axis=1)


def pso(
    f,                     
    D,                      # 维度
    N=100,                   # 粒子数
    iters=10000,              # 迭代次数
    bounds=(-5.12, 5.12),   # 位置边界
    vlimit=(-1, 1),     # 速度边界
    c1=0.6,
    c2=0.5,
    seed=0,
    verbose=True,
    restart_patience=1000, 
    restart_frac=0.5        # 重启比例
):
    rng = np.random.default_rng(seed)

    bounds = np.asarray(bounds, dtype=float)
    if bounds.shape == (2,):
        low = np.full(D, bounds[0])
        high = np.full(D, bounds[1])
    else:
        # (D,2)
        low = bounds[:, 0]
        high = bounds[:, 1]

    vlimit = np.asarray(vlimit, dtype=float)
    if vlimit.shape == (2,):
        vlow = np.full(D, vlimit[0])
        vhigh = np.full(D, vlimit[1])
    else:
        vlow = vlimit[:, 0]
        vhigh = vlimit[:, 1]

    
    # 初始化位置和速度
    x = low + (high - low) * rng.random((N, D))
    v = vlow + (vhigh - vlow) * rng.random((N, D))

    fx = f(x)
    personal_best_x = x.copy()
    personal_best_fit = fx.copy()

    best_idx = int(np.argmin(personal_best_fit))
    group_best_x = personal_best_x[best_idx].copy()
    group_best_fit = float(personal_best_fit[best_idx])
    record = np.empty(iters, dtype=float)
    count = 0  # 未改进计数

    w_max, w_min = 0.95, 0.30

    for it in range(iters):
        r1 = rng.random((N, D)) # 0到1
        r2 = rng.random((N, D))

        # 速度更新
        w = w_max - (w_max - w_min) * (it / max(1, (iters - 1))) # 线性退火 # max防止除以0
        v = w * v + c1 * r1 * (personal_best_x - x) + c2 * r2 * (group_best_x[None, :] - x)
        v = np.clip(v, vlow, vhigh)

        # 位置更新
        x = x + v
        x = np.clip(x, low, high) # 约束条件

        # 评估
        current_fit = f(x)

        # 更新个体最优
        improved = (current_fit < personal_best_fit) # 布尔索引
        personal_best_fit[improved] = current_fit[improved]
        personal_best_x[improved] = x[improved]

        # 更新全局最优
        best_idx = int(np.argmin(personal_best_fit))
        if float(personal_best_fit[best_idx]) < group_best_fit - 1e-15:
            group_best_fit = float(personal_best_fit[best_idx])
            group_best_x = personal_best_x[best_idx].copy()
            count = 0
        else:
            count += 1

        if restart_patience is not None and count >= restart_patience:
            num = int(restart_frac * N)
            worst = np.argsort(personal_best_fit)[-num:]
            x[worst] = low + (high - low) * rng.random((num, D))
            v[worst] = vlow + (vhigh - vlow) * rng.random((num, D))
            current_fit = f(x)
            # 重置其个体最优
            personal_best_x[worst] = x[worst]
            personal_best_fit[worst] = current_fit[worst]
            # 重新计算全局最优
            best_idx = int(np.argmin(personal_best_fit))
            group_best_fit = float(personal_best_fit[best_idx])
            group_best_x = personal_best_x[best_idx].copy()
            count = 0
            if verbose:
                print(f"iter={it+1}时触发重启, best_fit={group_best_fit:.6g}")    

        record[it] = group_best_fit

        if verbose and (it + 1) % max(1, iters // 10) == 0:
            print(f"iter {it+1:5d} | best_fit={group_best_fit:.6g}")

    return group_best_x, group_best_fit, record

if __name__ == "__main__":
    D = 10  
    best_x, best_fit, record = pso(
        f=f,     
        D=D,
        N=50,
        iters=1000000,
        bounds=(-5.12, 5.12),
        vlimit=(-0.5, 0.5),
        c1=0.6,
        c2=0.5,
        seed=0,
        restart_patience=1000, 
        restart_frac=0.5
    )

    print("best_fit:", best_fit)
    print("best_x:", best_x)

    plt.figure()
    plt.plot(record)
    plt.title("Best fitness")
    plt.xlabel("iter")
    plt.ylabel("best_fit")
    plt.show()

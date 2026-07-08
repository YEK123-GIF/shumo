
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

import scienceplots 

N = 10000.0

data = np.loadtxt("data.csv", delimiter=",", skiprows=1)
t_data = data[:, 0]
I_obs = data[:, 1]
R_obs = data[:, 2]

# 初始条件
I0 = I_obs[0]
R0 = R_obs[0]
S0 = N - I0 - R0 # 传染病模型中有守恒关系 S + I + R = N

y0 = [S0, I0, R0]


def sir_system(t, y, beta, gamma):
    """定义方程组"""
    S = y[0]
    I = y[1]
    R = y[2]

    dSdt = -beta * S * I / N
    dIdt = beta * S * I / N - gamma * I
    dRdt = gamma * I

    return [dSdt, dIdt, dRdt]


def solve_sir(theta, t_eval):
    beta = theta[0]
    gamma = theta[1]

    sol = solve_ivp(
        fun=lambda t, y: sir_system(
            t, y, beta, gamma
        ),
        t_span=(t_eval[0], t_eval[-1]),
        y0=y0,
        t_eval=t_eval,
        method="RK45", # 优先用RK45
        rtol=1e-8,
        atol=1e-10
    ) # 返回原始值

    if not sol.success:
        raise RuntimeError(sol.message)

    return sol.y 

def residual(theta):
    """损失函数"""

    try:
        predicted = solve_sir(theta, t_data)
    except RuntimeError:
        # 数值求解失败时返回大残差
        print("数值解决失败")
        return np.full(2 * len(t_data), 1e6)

    I_pred = predicted[1]
    R_pred = predicted[2]

    # 对不同变量进行尺度处理
    scale_I = np.max(I_obs)
    scale_R = np.max(R_obs)

    residual_I = (I_pred - I_obs) / scale_I # 归一化到[0, 1]
    residual_R = (R_pred - R_obs) / scale_R

    return np.concatenate([
        residual_I,
        residual_R
    ])


# 参数初始猜测
theta0 = [0.2, 0.05]

# 最小二乘拟合
result = least_squares( 
    fun=residual, # 损失函数
    x0=theta0,
    bounds=(
        [0.0, 0.0],
        [2.0, 2.0]
    )
)

beta_hat = result.x[0]
gamma_hat = result.x[1]

print("拟合传播率 beta =", beta_hat)
print("拟合康复率 gamma =", gamma_hat)
print("优化是否成功 =", result.success)
print("优化信息 =", result.message)


t_plot = np.linspace(
    t_data[0],
    t_data[-1],
    500
)

predicted_plot = solve_sir(
    [beta_hat, gamma_hat],
    t_plot
)

S_fit = predicted_plot[0]
I_fit = predicted_plot[1]
R_fit = predicted_plot[2]



plt.style.use([
        "science",
    ])

plt.figure()
plt.plot(t_plot, S_fit, label="$S(t)-t$")
plt.legend()
plt.savefig("image/S_fit.png")
plt.close()

plt.figure()
plt.plot(t_plot, I_fit, label="$I(t)-t$")
plt.scatter(t_data, I_obs)
plt.legend()
plt.savefig("image/I_fit.png")
plt.close()

plt.figure()
plt.plot(t_plot, R_fit, label="$R(t)-t$")
plt.scatter(t_data, R_obs)
plt.legend()
plt.savefig("image/R_fit.png")
plt.close()

plt.figure()
#plt.scatter(t_plot, S_fit+R_fit+I_fit, marker="x")
plt.plot(t_plot, np.ones(len(t_plot)) * N)
plt.savefig("image/N_fit.png")
plt.close()

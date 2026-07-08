import numpy as np
import matplotlib.pyplot as plt
import scienceplots
from scipy.integrate import solve_ivp
import pandas as pd
plt.rcParams['font.family'] = 'WenQuanYi Micro Hei' 

plt.rcParams['axes.unicode_minus'] = False



def Spiral(theta):
    # 螺线参数方程
    p = 0.55
    b = p / (2*np.pi)
    x = b * theta * np.cos(theta)
    y = b * theta * np.sin(theta)
    return [x, y]

def f(t, theta):
    p = 0.55
    b = p / (2*np.pi)
    return [-1 / (b * np.sqrt(1 + theta[0]**2))]

def solve_head(t_eval):
    # 求解头部位置
    sol = solve_ivp(
        f,
        t_span=(0, 400),
        y0=[32*np.pi],
        t_eval=[t_eval],
        method="RK45", 
        rtol=1e-8,
        atol=1e-10
    ) 

    return sol.y[0, 0]


def solve_location(t):
    # 求解当前t的位置
    # 利用位置递推公式和二分法求解
    theta_before = solve_head(t)
    thetas = [theta_before]
    
    def f1(delta, theta_before, L):
        # 递推公式
        p = 0.55
        b = p / (2*np.pi)
    
        return b**2 * (theta_before**2 + (theta_before + delta)**2 - 2*theta_before*(theta_before + delta)*np.cos(delta)) - L**2

    for i in range(223):
      

        if i == 0:
            L = 2.86
        else:
            L = 1.65
        p = 0.55
        b = p / (2*np.pi)
        delta_min = 0
        delta_max = L / (b*np.sqrt(1 + theta_before**2))  
        while f1(delta_max, theta_before, L) < 0:
            delta_max *= 2

        for j in range(250):
            delta_mid = (delta_min + delta_max) / 2
            temp = f1(delta_mid, theta_before, L)
            if temp > 0:
                delta_max = delta_mid
            else:
                delta_min = delta_mid
            
        delta = (delta_min + delta_max) / 2
        theta_before += delta
        thetas.append(theta_before)
               

    xys = [Spiral(theta) for theta in thetas]

    return xys, thetas

def solve_space(t, xys, thetas):
    # 求解当前t的速度
    v_before = 1
    speeds = [v_before]

    for i in range(1, 224):
      
        
        x_before, y_before = xys[i-1]
        theta_before = thetas[i-1]

       
        x_after, y_after = xys[i]
        theta_after = thetas[i]

        ei = np.array([(x_after - x_before)/np.sqrt((x_after - x_before)**2 + (y_after - y_before)**2), (y_after - y_before)/np.sqrt((x_after - x_before)**2 + (y_after - y_before)**2)]) # 板凳方向向量
        U_before = np.array([(np.cos(theta_before) - theta_before*np.sin(theta_before)) / np.sqrt(1 + theta_before**2), (np.sin(theta_before) + theta_before*np.cos(theta_before)) / np.sqrt(1 + theta_before**2)]) # 切线方向向量
        U_after = np.array([(np.cos(theta_after) - theta_after*np.sin(theta_after)) / np.sqrt(1 + theta_after**2), (np.sin(theta_after) + theta_after*np.cos(theta_after)) / np.sqrt(1 + theta_after**2)])

        v_after = v_before * np.dot(U_before, ei) / np.dot(U_after, ei)
        v_before = v_after
        speeds.append(v_after)

    return speeds


if __name__ == "__main__":
    ts = [0, 60, 120, 180, 240, 300]
    xyss = []
    speedss = []
    df1 = pd.DataFrame(columns=["0s", "60s", "120s", "180s", "240s", "300s"])
    df2 = pd.DataFrame(columns=["0s", "60s", "120s", "180s", "240s", "300s"])
    for t in ts:
        xys, thetas = solve_location(t)
        speeds = solve_space(t, xys, thetas)
        xyss.append(xys)
        speedss.append(speeds)
    for i in [0, 1, 51, 101, 151, 201, 223]:
        data1 = []
        data2 = []
        data3 = []
        for j in range(len(ts)):
            xys = xyss[j]
            speeds = speedss[j]

            x = xys[i][0]
            y = xys[i][1]
            speed = speeds[i]

            data1.append(round(x, 6))
            data2.append(round(y, 6))
            data3.append(round(speed, 6))

        df1.loc[len(df1)] = data1
        df1.loc[len(df1)] = data2
        df2.loc[len(df2)] = data3

    df1.index = ["龙头x", "龙头y", "第1节龙身x", "第1节龙身y", "第51节龙身x", "第51节龙身y", "第101节龙身x", "第101节龙身y", "第151节龙身x", "第151节龙身y", "第201节龙身x", "第201节龙身y", "龙尾（后）x", "龙尾（后）y"]
    df2.index = ["龙头速度", "第1节龙身速度", "第51节龙身速度", "第101节龙身速度", "第151节龙身速度", "第201节龙身速度", "龙尾（后）速度"]
    df1.to_csv("spiral_positions.csv", index=True)
    df2.to_csv("spiral_speeds.csv", index=True)


    








    
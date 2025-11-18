import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from pyshtools import constants
# 全局设置字体为微软雅黑
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示为方块的问题

def compute_J2n(GM, a, b, omega, n_max=10):
    """
    计算旋转椭球的低阶 J2n 系数

    参数
    ----
    GM : float
        引力常数 * 质量, 单位 [m^3/s^2]
    a : float
        赤道半径 (长半轴) [m]
    b : float
        极半径 (短半轴) [m]
    omega : float
        自转角速度 [rad/s]
    n_max : int
        计算到的最高阶次（偶数项，默认为 10）

    返回
    ----
    J_dict : dict
        {2: J2, 4: J4, ...} 的字典
    """

    ##参考GRS80/Moritz计算公式

    # 偏心率
    E=np.sqrt(a ** 2-b ** 2)
    aerfa=(a-b)/a
    e_prime=E/b
    e=e_prime*(1-aerfa)
    q0=1/2*((1+3/e_prime**2)*np.atan(e_prime)-3/e_prime)
    m=omega**2*a**2*b/GM

    J2=((e**2)/3)*(1-(2/15)*m*e_prime/q0)

    J_dict = {}
    for n in range(1, n_max // 2 + 1):
        J = ((-1) ** (n+1)) * 3*(e ** (2 * n)) / ((2 * n + 1)*(2 * n + 3))* (1 - n+5*n*J2/e**2)
        J_dict[2 * n] = J

    return J_dict


def plot_compare_J2n(J_dict1, J_dict2, label1="Planet 1", label2="Planet 2"):
    """
    输入:
        J_dict1, J_dict2 : {2: J2, 4: J4, ...}
        label1, label2   : 曲线标签
    输出:
        一张图，左图对比 |J2n|，右图对比比值 |J2n|/|J(2n-2)|
    """
    # 排序并取值
    orders1 = sorted(J_dict1.keys())
    values1 = [abs(J_dict1[k]) for k in orders1]
    ratios1 = [values1[i] / values1[i - 1] for i in range(1, len(values1))]

    orders2 = sorted(J_dict2.keys())
    values2 = [abs(J_dict2[k]) for k in orders2]
    ratios2 = [values2[i] / values2[i - 1] for i in range(1, len(values2))]

    # 作图
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # 左图: 绝对值
    axes[0].plot(orders1, values1, marker='o', label=label1)
    axes[0].plot(orders2, values2, marker='s', label=label2)
    axes[0].set_yscale('log')
    axes[0].set_xlabel("阶数(2n)")
    axes[0].set_ylabel("|J2n|")
    axes[0].set_title("(a)",y=-0.2)
    axes[0].grid(True, which="both", ls="--")
    axes[0].legend()

    # 右图: 比值
    axes[1].plot(orders1[1:], ratios1, marker='o', label=label1)
    axes[1].plot(orders2[1:], ratios2, marker='s', label=label2)
    axes[1].set_xlabel("阶数(2n)")
    axes[1].set_ylabel("|J2n| / |J(2n-2)|")
    axes[1].set_title("(b)",y=-0.2)
    axes[1].grid(True, ls="--")
    axes[1].legend()

    plt.tight_layout()
    plt.show()


# 使用示例：火星参数
GM_mars = constants.Mars.gm.value  # m^3/s^2
a_mars = constants.Mars.a.value # m
b_mars = constants.Mars.b.value  # m
omega_mars = constants.Mars.omega.value  # rad/s



GM_earth = constants.Earth._gm_egm2008.value
a_earth =6378137
b_earth =6356752.3141
omega_earth = constants.Earth._omega_egm2008.value

#J_earth= compute_J2n(GM_earth, a_earth, b_earth, omega_earth, n_max=10)
#print(J_earth)

#J_mars = compute_J2n(GM_mars, a_mars, b_mars, omega_mars, n_max=10)
#print(J_mars)

J_dict_earth = {2: 0.0010826298356341442, 4: -2.37091127274212e-06, 6: 6.0834653360517075e-09,8:-1.4268110448474358e-11,10:1.2143935355411552e-14}
J_dict_mars={2:0.0019554843239265813,4:-8.15784354757343e-06,6:4.3892370763846066e-08,8:-2.6891523475595945e-10,10:1.7800193603385405e-12}
plot_compare_J2n(J_dict_earth, J_dict_mars, label1="地球", label2="火星")


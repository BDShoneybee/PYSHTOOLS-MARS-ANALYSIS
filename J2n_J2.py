import matplotlib.pyplot as plt
import numpy as np
import matplotlib

# 全局设置字体为微软雅黑
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示为方块的问题

# === 数据输入 ===
J_dict_earth = {
    2: 0.0010826298356341442,
    4: -2.37091127274212e-06,
    6: 6.0834653360517075e-09,
    8: -1.4268110448474358e-11,
    10: 1.2143935355411552e-14
}

J_dict_mars = {
    2: 0.0019554843239265813,
    4: -8.15784354757343e-06,
    6: 4.3892370763846066e-08,
    8: -2.6891523475595945e-10,
    10: 1.7800193603385405e-12
}

# === 归一化处理（后面4个数除以第一个数） ===
keys = sorted(J_dict_earth.keys())[1:]  # [4,6,8,10]
earth_ratios = np.log(np.abs([J_dict_earth[k] / J_dict_earth[2] for k in keys]))
mars_ratios = np.log(np.abs([J_dict_mars[k] / J_dict_mars[2] for k in keys]))

# === 绘制折线图 ===
plt.figure(figsize=(6,4))
plt.plot(keys, earth_ratios, marker='o', label='地球')
plt.plot(keys, mars_ratios, marker='s', label='火星')

plt.title("")
plt.xlabel("阶数n")
plt.ylabel("log( | $J_2n  /  J_2$ | )")
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()
plt.tight_layout()
plt.show()

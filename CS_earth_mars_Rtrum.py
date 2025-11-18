import pyshtools as pysh
import matplotlib.pyplot as plt
import matplotlib

# 全局设置字体为微软雅黑
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示为方块的问题
# 载入球谐模型
clm_mars = pysh.datasets.Mars.GMM3()
clm_earth = pysh.datasets.Earth.EGM2008()

# 设置最大阶次
lmax = 30



Rtrum_mars = clm_mars.Rtrum(function='radial', lmax=lmax, unit='per_l')
Rtrum_earth = clm_earth.Rtrum(function='radial', lmax=lmax, unit='per_l')

# 绘图
degrees = range(lmax + 1)
plt.figure(figsize=(8, 5))
plt.plot(degrees, Rtrum_mars, 'r-o', label='火星(GMM3)')
plt.plot(degrees, Rtrum_earth, 'b-s', label='地球(EGM2008)')

# 设置对数坐标显示功率谱变化
plt.yscale('log')

# 坐标轴与标题
plt.xlabel('球谐函数阶次')
plt.ylabel('阶系数平方和')
plt.title('')
plt.legend()
plt.grid(True, which='both', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()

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

# 计算功率谱（以 geoid 为例）
spectrum_mars,errors_mars = clm_mars.spectrum(function='radial', lmax=lmax, unit='per_l')
spectrum_earth,errors_earth = clm_earth.spectrum(function='radial', lmax=lmax, unit='per_l')


Rtrum_mars = clm_mars.Rtrum(function='radial', lmax=lmax, unit='per_l')
Rtrum_earth = clm_earth.Rtrum(function='radial', lmax=lmax, unit='per_l')

# 绘图
degrees = range(lmax + 1)
plt.figure(figsize=(8, 5))
plt.plot(degrees, spectrum_mars, 'r-o', label='火星(GMM3)')
plt.plot(degrees, spectrum_earth, 'b-s', label='地球(EGM2008)')

# 设置对数坐标显示功率谱变化
plt.yscale('log')

# 坐标轴与标题
plt.xlabel('球谐函数阶次')
plt.ylabel('功率谱(m$^2$/s$^4$)')
plt.title('')
plt.legend()
plt.grid(True, which='both', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()

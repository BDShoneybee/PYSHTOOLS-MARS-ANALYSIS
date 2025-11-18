import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.special import lpmv
from matplotlib.ticker import FormatStrFormatter
from pyshtools import constants
import pyshtools as pysh
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 先中文，再兜底西文字体
plt.rcParams['axes.unicode_minus'] = False

def ellipsoid_radius(a, b, lat_rad):
    """
    计算旋转椭球表面点至质心的距离
    输入:
        a : 长半轴 (equatorial radius)
        b : 短半轴 (polar radius)
        lat_rad: 纬度 (radius, geocentric latitude)
    返回:
        r : 椭球质心到表面点的距离
    """
    r = 1.0 / np.sqrt((np.cos(lat_rad)**2)/(a**2) + (np.sin(lat_rad)**2)/(b**2))
    return r
def gravity_r_component(GM, a, b, omega, J_dict, lat, r=None):
    """
    计算正常重力场 (Clairaut/MacCullagh 展开 + 自转离心力)

    参数
    ----
    GM : float
        引力常数乘以天体质量 (m^3/s^2)
    a : float
        赤道半径 (m)
    omega : float
        自转角速度 (rad/s)
    J_dict : dict
        J2n 系数字典，例如 {2: J2, 4: J4, 6: J6}
    lat : array_like
        纬度 (弧度制)
    r : float, optional
        半径，若为空则默认取 r=a

    返回
    ----
    g : ndarray
        给定纬度处的正常重力加速度 (m/s^2)
    """
    lat = np.atleast_1d(lat)
    r = ellipsoid_radius(a,b,lat)
    if r is None:
        r = a  # 默认在参考椭球面上

    # 余纬 θ = 90° - φ
    theta = np.pi/2 - lat
    cos_theta = np.cos(theta)

    # 基础引力项
    g = GM / r**2

    # 球谐修正项
    correction = np.zeros_like(lat, dtype=float)
    for n, Jval in J_dict.items():
        if n % 2 == 0:  # 只取偶数项
            Pn = lpmv(0, n, cos_theta)  # P_n(cos θ)
            correction += (n + 1) * Jval * (a/r)**n * Pn

    g *= (1 - correction)

    # 加上离心力项
    qq=omega ** 2 * r * np.sin(theta) ** 2
    g -= omega**2 * r * np.sin(theta)**2

    return g
def plot_gravity_difference(lat_deg, g_diff, title="Gravity Difference vs Latitude"):
    """
    绘制重力差随纬度变化的曲线

    参数
    ----------
    lat_deg : array-like
        纬度数组，单位：度
    g_diff : array-like
        对应纬度的重力差
    title : str, optional
        图表标题，默认 "Gravity Difference vs Latitude"
    """
    plt.figure(figsize=(8, 4))
    plt.plot(lat_deg, g_diff, linewidth=2)
    plt.xlabel("纬度 (°)")
    plt.ylabel("重力差值/mGal")
    plt.title(title)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.show()

#火星参数
GM_mars = constants.Mars.gm.value  # m^3/s^2
a_mars = constants.Mars.a.value # m
b_mars = constants.Mars.b.value  # m
f_mars = constants.Mars.f.value
omega_mars = constants.Mars.omega.value  # rad/s
J_dict_mars={2:0.0019554843239265813,4:-8.15784354757343e-06,6:4.3892370763846066e-08,8:-2.6891523475595945e-10,10:1.7800193603385405e-12}


# 纬度从 -90° 到 90°
lat_deg = np.linspace(-90, 90, 181)
lat_rad = np.radians(lat_deg)

g_normal = pysh.gravmag.NormalGravity(lat_deg, GM_mars, omega_mars, a_mars, b_mars)
mars_g_r_vals = gravity_r_component(GM_mars, a_mars, b_mars , omega_mars, J_dict_mars, lat_rad) #径向
g_diff=(mars_g_r_vals-g_normal)*1e5

plot_gravity_difference(lat_deg, g_diff, title="")

aaa=1
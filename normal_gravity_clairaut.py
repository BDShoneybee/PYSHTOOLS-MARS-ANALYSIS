import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.special import lpmv
from matplotlib.ticker import FormatStrFormatter
from pyshtools import constants



# 全局设置字体为微软雅黑
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示为方块的问题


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


def gravity_theta_component(GM, a, b, omega, J_dict, lat, r=None, eps=1e-12):
    """
    计算纬向总分量 g_theta (包含引力位 + 离心势)

    参数：
        r     : 点到质心的距离 (m)
        theta : 余纬 (colatitude, 弧度制, theta=0 为北极)
        GM    : 引力常数 * 质量 (m^3/s^2)
        a     : 赤道半径 (m)
        J     : dict，J2n 系数，例如 {2: J2, 4: J4, 6: J6, ...}
        omega : 自转角速度 (rad/s)

    返回：
        g_theta : 纬向总分量 (m/s^2)
    """
    # 转弧度
    lat = np.radians(lat_deg)
    if r is None:
        r = ellipsoid_radius(a, b, lat)

    theta = np.pi / 2 - lat  # 余纬
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)

    # 防止 cosθ = ±1 导致除零
    x = np.clip(cos_theta, -1 + eps, 1 - eps)

    g_theta_grav = 0.0

    # 遍历 J 系数
    for n, Jn in J_dict.items():
        # P_n(x)
        Pn = lpmv(0, n, x)
        if n > 0:
            Pn_minus1 = lpmv(0, n - 1, x)
            Pn_prime = n * (Pn_minus1 - x * Pn) / (1 - x ** 2)
        else:
            Pn_prime = 0.0

        g_theta_grav += Jn * (a / r) ** n * sin_theta * Pn_prime

    g_theta_grav *= -GM / r ** 2

    # 离心项
    g_theta_cent = omega ** 2 * r * sin_theta * cos_theta

    return g_theta_grav + g_theta_cent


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

def gravity_flattening_percent(g_vals):
    gravity_flattening = (np.max(g_vals) - np.min(g_vals)) / np.min(g_vals)
    gravity_flattening_percent = gravity_flattening * 100
    return gravity_flattening_percent

def plot_clairaut_gravity(lat_deg,vals,gravity_flattening_percent,name="地球"):
    plt.plot(lat_deg, vals)
    plt.xlabel("纬度°\n（b）")
    plt.xlim(min(-98, lat_deg.min()), max(98, lat_deg.max()))
    plt.xticks(np.arange(-90, 91, 30))
    plt.ylabel("重力值(m/$^2$)")
    plt.gca().yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    plt.title('')
    text_str = f"扁率 ≈ {gravity_flattening_percent:.2f}%"
    if(name=='地球'):
        plt.text(35, 9.785, text_str, fontsize=12, color='blue', bbox=dict(facecolor='white', edgecolor='gray'))
    else:
        plt.text(35, 3.7125, text_str, fontsize=12, color='blue', bbox=dict(facecolor='white', edgecolor='gray'))
    plt.grid(True)
    plt.savefig('基于J系数展开的'+name+'低阶正常重力场随纬度变化图')
    plt.show()


# 地球参数
GM_earth = constants.Earth._gm_egm2008.value
a_earth =6378137
b_earth =6356752.3141
omega_earth = constants.Earth._omega_egm2008.value
J_dict_earth = {2: 0.0010826298356341442, 4: -2.37091127274212e-06, 6: 6.0834653360517075e-09,8:-1.4268110448474358e-11,10:1.2143935355411552e-14}


#火星参数
GM_mars = constants.Mars.gm.value  # m^3/s^2
a_mars = constants.Mars.a.value # m
b_mars = constants.Mars.b.value  # m
omega_mars = constants.Mars.omega.value  # rad/s
J_dict_mars={2:0.0019554843239265813,4:-8.15784354757343e-06,6:4.3892370763846066e-08,8:-2.6891523475595945e-10,10:1.7800193603385405e-12}

# 纬度从 -90° 到 90°
lat_deg = np.linspace(-90, 90, 181)
lat_rad = np.radians(lat_deg)

#地球克莱优展开两分量重力及总重力
earth_g_r_vals = gravity_r_component(GM_earth, a_earth, b_earth , omega_earth, J_dict_earth, lat_rad)  #径向
earth_g_theta_vals = gravity_theta_component(GM_earth, a_earth, b_earth , omega_earth, J_dict_earth, lat_rad) #角向
earth_g_total=np.sqrt(earth_g_r_vals**2+earth_g_theta_vals**2)  #总
earth_gravity_flattening_percent=gravity_flattening_percent(earth_g_r_vals) #重力扁率

#火星克莱优展开两分量重力及总重力
mars_g_r_vals = gravity_r_component(GM_mars, a_mars, b_mars , omega_mars, J_dict_mars, lat_rad) #径向
mars_g_theta_vals = gravity_theta_component(GM_mars, a_mars, b_mars , omega_mars, J_dict_mars, lat_rad) #角向
mars_g_total=np.sqrt(mars_g_r_vals**2+mars_g_theta_vals**2) #总
mars_gravity_flattening_percent=gravity_flattening_percent(mars_g_r_vals) #重力扁率

plot_clairaut_gravity(lat_deg,earth_g_r_vals,earth_gravity_flattening_percent,"地球")
plot_clairaut_gravity(lat_deg,mars_g_r_vals,mars_gravity_flattening_percent,"火星")








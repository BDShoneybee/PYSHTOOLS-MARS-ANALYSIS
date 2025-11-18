import numpy as np
import pyshtools as pysh
from pyshtools import constants
import cartopy, shapely
import cartopy.crs as ccrs
from cartopy.crs import Globe
import cartopy.feature as cfeature
print(cartopy.__version__)
print(shapely.__version__)
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 先中文，再兜底西文字体
plt.rcParams['axes.unicode_minus'] = False

#GMM3-J2N系数
def subtract_clairaut_from_gmm(clm_gmm, J2n_dict):
    """
    在系数域中，用 Clairaut J2n 系数修正 GMM-3 的球谐系数。

    参数
    ----
    clm_gmm : SHGravCoeffs
        GMM-3 的球谐系数对象 (pyshtools 的 SHGravCoeffs)。
    J2n_dict : dict
        {n: J2n值} 例如 {2: J2, 4: J4, 6: J6, ...}，注意这里的 n 是阶数。

    返回
    ----
    clm_new : SHGravCoeffs
        修正后的球谐系数对象。
    """

    # 拷贝一份系数对象，避免修改原始 GMM-3
    clm_new = clm_gmm.copy()

    # 遍历提供的 J2n 系数，更新 C_{n,0}
    for n, Jval in J2n_dict.items():
        # 转换关系: J2n = -C_{2n,0} / sqrt(2n+1)
        C_clairaut = -Jval / np.sqrt(2*n + 1)

        # 获取原始 GMM-3 系数
        C_gmm = clm_new.coeffs[0, n, 0]  # m=0

        # 系数相减
        clm_new.coeffs[0, n, 0] = C_gmm - C_clairaut

    return clm_new
#置为0系数阵
def create_zero_coff (clm_gmm):
    clm_zero = clm_gmm.copy()        # 复制对象保留元数据
    clm_zero.coeffs[:] = 0.0     # 将 Cnm 和 Snm 全部设为 0
    if clm_zero.errors is not None:
        clm_zero.errors[:] = 0.0 # 如果有误差数组，也清零
    return clm_zero
#减去songlima正常重力值
def subtract_normal_gravity(grid, gm, omega, a, b):
    """
    对 grid.rad.data 数组逐点减去 Somigliana 正常重力，返回新数组。

    参数
    ----
    grid : pyshtools.SHGravGrid 或等价对象
        必须有属性 grid.rad.data (2D ndarray, m/s^2)
    gm, omega, a, b : float
        分别是 GM (m^3/s^2), 自转角速度 (rad/s), 椭球长半轴 a (m), 短半轴 b (m)

    返回
    ----
    rad_disturbance : ndarray
        自由空气重力异常，shape 和 grid.rad.data 一致
    """
    nlat, nlon = grid.rad.data.shape

    # 生成纬度数组 (从北到南)
    lat_deg = np.linspace(90 - 90/nlat, -90 + 90/nlat, nlat)  # Driscoll-Healy 格点

    # 计算每条纬度圈的正常重力
    gamma = pysh.gravmag.NormalGravity(lat_deg, gm, omega, a, b)  # shape=(nlat,)

    # 广播到 2D
    gamma_2d = gamma[:, np.newaxis]  # shape=(nlat,1)

    # 逐点相减
    rad_disturbance = grid.rad.data - gamma_2d

    return rad_disturbance
#利用cartopy绘制火星投影图
def plot_gravity_map(data, cmap='coolwarm', title='自由空气重力异常 (m/s²)',
                     central_lon=0, lat_min=-90, lat_max=90, savefig=None):
    """
    绘制 Mollweide 投影的重力异常图，支持火星等非地球天体。

    参数
    、
    ----
    data : 2D ndarray
        栅格数据，shape = (nlat, nlon)
    cmap : str
        matplotlib 颜色方案，例如 'coolwarm', 'viridis', 'RdBu_r'
    title : str
        图标题
    central_lon : float
        投影中央经线
    lat_min, lat_max : float
        数据纬度范围
    savefig : str 或 None
        如果给出文件名，将图保存到该路径
    """

    # === 1. 准备网格坐标 ===
    nlat, nlon = data.shape
    lats = np.linspace(lat_max - (lat_max - lat_min) / nlat / 2,
                       lat_min + (lat_max - lat_min) / nlat / 2, nlat)
    lons = np.linspace(0, 360 - 360 / nlon, nlon)
    lon2d, lat2d = np.meshgrid(lons, lats)


    # === 2. 定义火星的 Globe 参数 ===
    mars_radius = 3396190.0  # m, 火星平均半径
    mars_globe = Globe(ellipse=None, semimajor_axis=mars_radius, semiminor_axis=mars_radius)

    # === 3. 设置 Mollweide 投影，使用火星的 Globe ===
    proj = ccrs.Mollweide(central_longitude=central_lon, globe=mars_globe)

    # === 4. 绘图 ===
    fig, ax = plt.subplots(subplot_kw={'projection': proj}, figsize=(11, 6))

    # 替换 transform=ccrs.PlateCarree() 为火星版本
    mars_plate = ccrs.PlateCarree(globe=mars_globe)

    # 栅格绘制
    im = ax.pcolormesh(lon2d, lat2d, data,
                       transform=mars_plate, cmap=cmap)

    # 添加网格线
    gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.4)
    gl.top_labels = False
    gl.right_labels = False

    # 标题
    ax.set_title(title, fontsize=14)

    # 颜色条
    cbar = plt.colorbar(im, ax=ax, orientation='horizontal', pad=0.05, aspect=40)
    cbar.set_label('m/s²')

    # 保存或显示
    if savefig:
        plt.savefig(savefig, dpi=300, bbox_inches='tight')
    plt.show()




# 读取 GMM-3 系数

#导入火星GMM3重力场
clm_GMM3 = pysh.datasets.Mars.GMM3()
clm_GMM3.info()
#导入火星物理参数
GM = constants.Mars.gm.value  # m^3/s^2
a = constants.Mars.a.value
b = constants.Mars.b.value
f = constants.Mars.f.value
omega = constants.Mars.omega.value
u0 = constants.Mars.u0.value
J_dict_mars={2:0.0019554843239265813,4:-8.15784354757343e-06,6:4.3892370763846066e-08,8:-2.6891523475595945e-10,10:1.7800193603385405e-12}

# 全0系数阵
clm_zero = create_zero_coff(clm_GMM3)
# GMM-3 去除掉J2n系数后的系数
clm_GMM3_Sub_J2N = subtract_clairaut_from_gmm(clm_GMM3, J_dict_mars)
# 只残留J2N系数的
clm_J2N=clm_GMM3-clm_GMM3_Sub_J2N


# 展布为格点
grid_normal = clm_zero.expand(lmax=80, a=a, f=f,sampling=2,normal_gravity=False)
grid_normal_Sub_Normal = clm_GMM3.expand(lmax=80, a=a, f=f,sampling=2,normal_gravity=True)

grid_GMM3 = clm_GMM3.expand(lmax=80, a=a, f=f,sampling=2,normal_gravity=False)
grid_GMM3_Sub_Normal = clm_GMM3.expand(lmax=80, a=a, f=f,sampling=2,normal_gravity=True)

grid_GMM3_Sub_J2N = clm_GMM3_Sub_J2N.expand(lmax=80, a=a, f=f,sampling=2,normal_gravity=False)
grid_GMM3_Sub_J2N_Sub_Normal = clm_GMM3_Sub_J2N.expand(lmax=80, a=a, f=f,sampling=2,normal_gravity=True)

grid_J2N=clm_J2N.expand(lmax=80, a=a, f=f,sampling=2,normal_gravity=False)
grid_J2N_Sub_Normal=clm_J2N.expand(lmax=80, a=a, f=f,sampling=2,normal_gravity=True)
'''
三种场-正常：1.GMM3径向重力-正常；2.GMM3-J2N径向重力-正常；3.J2N径向重力-正常
'''
grid_GMM3.rad.data=-grid_GMM3.rad.data
grid_GMM3_Sub_J2N.rad.data=-grid_GMM3_Sub_J2N.rad.data
grid_J2N.rad.data=-grid_J2N.rad.data
grid_GMM3_Sub_J2N.rad.data=grid_GMM3.rad.data-grid_J2N.rad.data

grid_GMM3_Sub_Normal.rad.data=subtract_normal_gravity(grid_GMM3,GM,omega,a,b)
grid_GMM3_Sub_J2N_Sub_Normal.rad.data=subtract_normal_gravity(grid_GMM3_Sub_J2N,GM,omega,a,b)
grid_J2N_Sub_Normal.rad.data=subtract_normal_gravity(grid_J2N,GM,omega,a,b)

grid_GMM3_Sub_J2N.rad.data=grid_GMM3_Sub_J2N.rad.data*1e5



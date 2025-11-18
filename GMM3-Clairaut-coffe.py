import numpy as np
import pyshtools as pysh
from pyshtools import constants
import cartopy, shapely
import cartopy.crs as ccrs
from cartopy.crs import Globe
print(cartopy.__version__)
print(shapely.__version__)
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm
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
def plot_contours(data, low_pct=5, high_pct=95, interval=20):
    ny, nx = data.shape
    lons = np.linspace(0, 360, nx)
    lats = np.linspace(90, -90, ny)
    Lon, Lat = np.meshgrid(lons, lats)

    # 去掉极值
    low, high = np.nanpercentile(data, [low_pct, high_pct])
    data_masked = np.where((data < low) | (data > high), np.nan, data)

    levels = np.arange(np.floor(np.nanmin(data_masked)/interval)*interval,
                       np.ceil(np.nanmax(data_masked)/interval)*interval + interval, interval)

    plt.figure(figsize=(12,6))
    cf = plt.contourf(Lon, Lat, data_masked, levels=levels, cmap='viridis')
    cs = plt.contour(Lon, Lat, data_masked, levels=levels, colors='k', linewidths=0.5)
    plt.clabel(cs, fmt='%d', fontsize=8)
    plt.xlabel('经度'); plt.ylabel('纬度')
    plt.colorbar(cf, label='重力异常（mGal）')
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

def set_lmax(lmax=120):
    # 展布为格点
    grid_normal = clm_zero.expand(lmax=lmax, a=a, f=f, sampling=2, normal_gravity=False)
    grid_normal_Sub_Normal = clm_GMM3.expand(lmax=lmax, a=a, f=f, sampling=2, normal_gravity=True)

    grid_GMM3 = clm_GMM3.expand(lmax=lmax, a=a, f=f, sampling=2, normal_gravity=False)
    grid_GMM3_Sub_Normal = clm_GMM3.expand(lmax=lmax, a=a, f=f, sampling=2, normal_gravity=True)

    grid_GMM3_Sub_J2N = clm_GMM3_Sub_J2N.expand(lmax=lmax, a=a, f=f, sampling=2, normal_gravity=False)
    grid_GMM3_Sub_J2N_Sub_Normal = clm_GMM3_Sub_J2N.expand(lmax=lmax, a=a, f=f, sampling=2, normal_gravity=True)

    grid_J2N = clm_J2N.expand(lmax=lmax, a=a, f=f, sampling=2, normal_gravity=False)
    grid_J2N_Sub_Normal = clm_J2N.expand(lmax=lmax, a=a, f=f, sampling=2, normal_gravity=True)
    return grid_normal,grid_normal_Sub_Normal,grid_GMM3,grid_GMM3_Sub_Normal,grid_GMM3_Sub_J2N,grid_GMM3_Sub_J2N_Sub_Normal,grid_J2N,grid_J2N_Sub_Normal

grid_normal,grid_normal_Sub_Normal,grid_GMM3,grid_GMM3_Sub_Normal,grid_GMM3_Sub_J2N,grid_GMM3_Sub_J2N_Sub_Normal,grid_J2N,grid_J2N_Sub_Normal=set_lmax(20)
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
'''
设置绘图画布
'''
fig, axes = plt.subplots(2, 1, figsize=(10, 10))


'''
配色方案
'''

# 1️⃣ 定义分段色彩（从负值到正值）
colors = [
    (0.0, '#000000'),  # -750 黑
    (0.06, '#1a1a6e'), # 深蓝
    (0.12, '#3a6edb'), # 浅蓝
    (0.144, '#4ad182'), # 浅绿 (接近0左)
    (0.17, '#ffff00'), # 黄色 (0)
    (0.19, '#F0803C'), # 黄红色
    (0.28, '#ff0000'), # 红色
    (0.32, '#8b4513'), # 棕色
    (0.39, '#A0522D'), # 浅棕
    (0.61, '#D2B48C'), # 杏色
    (0.83, '#F5DEB3'), # 米色
    (1.0, '#ffffff')   # 白色 (3750)
]

# 2️⃣ 创建 colormap
cmap = LinearSegmentedColormap.from_list("custom_cmap", colors)
# 3️⃣ 定义范围和归一化
bounds = [-750, -500, -200, -100, 0, 100, 500, 700,1000,2000,3000, 3750]
norm = BoundaryNorm(bounds, ncolors=cmap.N, clip=True)

'''
三种绘图：1.GMM3径向重力；2.GMM3-J2n公式计算的正常场
'''
grid_GMM3.plot_rad(projection=ccrs.Mollweide(),ax=axes[0],cb_label='(a)',colorbar="bottom")
grid_GMM3_Sub_J2N.rad.data=grid_GMM3_Sub_J2N.rad.data*1e5
grid_GMM3_Sub_J2N.plot_rad(projection=ccrs.Mollweide(),ax=axes[1],cmap=cmap,cb_label='(b)',colorbar="bottom")



#plot_gravity_map(grid_GMM3_Sub_Normal.rad.data, cmap='coolwarm', title='自由空气重力异常 (m/s²)',
#                     central_lon=0, lat_min=-90, lat_max=90, savefig=None)

'''
现在就是在shtools .expand 去除正常重力场功能失效的情况下，想要通过处理系数的方法/处理栅格的方法来实现去除正常场，但是现在发现置为0的这样一个系数展开的正常场存在问题！！！

'''
data = grid_GMM3_Sub_J2N.rad.data           # (nlat, nlon) 的 numpy 数组
mid = data.shape[1] // 2
# 切分左右两部分
left = data[:, :mid]
right = data[:, mid:]
# 拼接：右半部分放在左边，左半部分放在右边
result = np.hstack([right, left])

plot_contours(result,0,100,20)





plt.show(block=True)  # 阻塞程序，直到手动关闭窗口
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.special import lpmv
from matplotlib.ticker import FormatStrFormatter
from pyshtools import constants
import pyshtools as pysh
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 先中文，再兜底西文字体
plt.rcParams['axes.unicode_minus'] = False

clm_GMM3 = pysh.datasets.Mars.GMM3()
clm_earth= pysh.datasets.Earth.EGM2008()


def plot_lower_triangle_log(clm_norm,C2, ax,title,lable):
    C20 =  abs(C2) # C20 分量
    abs_data = np.abs(clm_norm[0:30,0:30])/C20
    log_data = np.log10(abs_data)

    # 屏蔽上三角（m > n）
    mask = np.ones_like(log_data, dtype=bool)
    for n in range(log_data.shape[0]):
        mask[n, :n+1] = False  # 保留下三角

    log_data_masked = np.ma.masked_where(mask, log_data)
    cmap = plt.cm.RdBu_r
    cmap.set_bad(color='white')  # 屏蔽区显示白色

    im = ax.imshow(log_data_masked, origin="lower", aspect="auto",
                    cmap=cmap, interpolation="nearest")
    plt.colorbar(im, ax=ax, label=lable)

    ax.set_xlabel("阶数 m")
    ax.set_ylabel("次数 n")
    ax.set_title(title,y=-0.15)

plt.show()

fig, axes = plt.subplots(2, 2, figsize=(10, 10))

plot_lower_triangle_log(clm_GMM3.coeffs[0],clm_GMM3.coeffs[0,2,0],ax=axes[0,0],title='(a)',lable=r"$\log_{10}|C_{nm}/C_{20}|$")
plot_lower_triangle_log(clm_GMM3.coeffs[1],clm_GMM3.coeffs[0,2,0],ax=axes[0,1],title='(b)',lable=r"$\log_{10}|S_{nm}/C_{20}|$")
plot_lower_triangle_log(clm_earth.coeffs[0],clm_earth.coeffs[0,2,0],ax=axes[1,0],title='(c)',lable=r"$\log_{10}|C_{nm}/C_{20}|$")
plot_lower_triangle_log(clm_earth.coeffs[1],clm_earth.coeffs[0,2,0],ax=axes[1,1],title='(d)',lable=r"$\log_{10}|S_{nm}/C_{20}|$")

plt.tight_layout()
plt.show()
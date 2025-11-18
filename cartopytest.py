import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import pyshtools as pysh

# 1. 载入数据
clm = pysh.datasets.Mars.GMM3()
grid = clm.expand(lmax=120,sampling=2,normal_gravity=False)

# 2. 创建Mollweide投影
fig, ax = plt.subplots(figsize=(10, 5),
                       subplot_kw={'projection': ccrs.Mollweide()})


# 3. 把 ax 传给 plot_rad 并接收返回值
result = grid.plot_rad(
    projection=ccrs.Mollweide(),
    cmap='summer',
    colorbar='bottom',
    cb_label='$g_r$, m s$^{-2}$',
    ax=ax,
    show=False
)

plt.show()

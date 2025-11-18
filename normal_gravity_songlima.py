import pyshtools as pysh

# 例子：WGS84 椭球参数
a = 6378137.0       # 长半轴 (m)
f = 1.0 / 298.257223563  # 扁率
gm = 3.986004418e14 # 地球引力常数 (m^3/s^2)
omega = 7.292115e-5 # 地球自转角速度 (rad/s)

lat = 45.0  # 纬度 (度)

g_normal = pysh.gravmag.NormalGravity(lat, gm, omega, a, f)
print(f"纬度 {lat}° 的正常重力: {g_normal:.6f} m/s²")


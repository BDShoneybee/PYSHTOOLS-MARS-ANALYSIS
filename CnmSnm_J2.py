import numpy as np
import matplotlib.pyplot as plt
import pyshtools as pysh

# 1. 读取 GMM-3 模型
clm = pysh.datasets.Mars.GMM3()  # SHCoeffs 对象
lmax = clm.lmax  # 最大阶数（120）
print(f"GMM-3 最大阶数 lmax = {lmax}")

# 2. 取出 Cnm, Snm
C = clm.coeffs[0]  # shape = (lmax+1, lmax+1)
S = clm.coeffs[1]

# 3. 除以 J2
J2_value = 0.0019554843239265813  # ⚠️ 这里换成你自己计算的 J2
C_div = C / J2_value
S_div = S / J2_value

# 4. 重新构造一个新的 SHCoeffs 对象
clm_div = pysh.SHCoeffs.from_array(
    np.array([C_div, S_div]),
    normalization=clm.normalization,
    csphase=clm.csphase,
    lmax=lmax,
    copy=False
)

# 5. 计算每个阶次的功率谱
power = clm_div.spectrum()  # 返回长度 lmax+1 的数组
degrees = np.arange(lmax + 1)

# 6. 画谱分析图
plt.figure(figsize=(8, 5))
plt.semilogy(degrees, power, marker='o', markersize=3, linewidth=1)
plt.xlabel("Degree (l)")
plt.ylabel("Power normalized by J2")
plt.title("Mars GMM-3 Degree Power Spectrum (Normalized by J2)")
plt.grid(True, which='both', linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()

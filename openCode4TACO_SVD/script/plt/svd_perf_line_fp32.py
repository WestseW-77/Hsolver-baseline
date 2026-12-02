import matplotlib.pyplot as plt
import numpy as np

import pandas as pd

plt.rcParams.update({'font.size': 16})

# 示例数据
x = [1024, 2048, 4096, 8192, 16384, 32768]
labels = ['1024','2048','4096','8192', '16384', '32768']


cusolverSVD_file = '../data/tmp/cusolverSGeSVD.xlsx'
df = pd.read_excel(cusolverSVD_file, engine='openpyxl')    
cuSOLVERSVD = df['cusolverGeSVD time'].values/1000

print("cuSOLVERSVD:", cuSOLVERSVD)

cuSOLVERSVD_FLops = 8.0/3.0 * 1.0e-12 * (np.array(x)**3) / cuSOLVERSVD


MAGMASVD_file = '../data/tmp/magma_sgesvd.xlsx'
df = pd.read_excel(MAGMASVD_file, engine='openpyxl')    
MAGMASVD = df['total(s)'].values/1000

print("MAGMASVD:", MAGMASVD)

MAGMASVD_FLops = 8.0/3.0 * 1.0e-12 * (np.array(x)**3) / MAGMASVD


cusolverEVD_file = '../data/tmp/cusolverDsyEVD.xlsx'
df = pd.read_excel(cusolverEVD_file, engine='openpyxl')    
cuSOLVEREVD = df['cusolversyEVD time'].values/1000

print("cuSOLVEREVD:", cuSOLVEREVD)


ourSVD_file = '../data/tmp/ourEVD4SVD.xlsx'
df = pd.read_excel(ourSVD_file, engine='openpyxl')    
ourEVD = df['Total_time(ms)'].values/1000

print("ourEVD:", ourEVD)


ourSYRK = df['Compute A_AT time(ms)'].values/1000

print("ourSYRK:", ourSYRK)


ourEVD = np.minimum(ourEVD, cuSOLVEREVD)

ourSVD = ourEVD + ourSYRK

ourSVD_FLops = 8.0/3.0 * 1.0e-12 * (np.array(x)**3) / ourSVD

cuSOLVERSVDx = cuSOLVERSVD / ourSVD

MAGMASVDx = cuSOLVERSVD / MAGMASVD

x_plot_indices = np.arange(len(x)) # 为绘图和刻度创建均匀间隔的索引


fig, ax = plt.subplots()


ax.plot(x_plot_indices, cuSOLVERSVD_FLops, label='cuSOLVER FP32 SVD', color='#6b7eb9',marker='s', markersize=2)

ax.plot(x_plot_indices, ourSVD_FLops, label='Proposed EVD based FP32 SVD', color='#fea040', marker='s', markersize=2)

ax.plot(x_plot_indices, MAGMASVD_FLops, label='MAGMA FP32 SVD', color='#9467bd', marker='s', markersize=2)


# 标注每个数据点
for i in range(len(x)):
    if i == 0:
        ax.annotate(f'{cuSOLVERSVDx[i]:.2f}x', (x_plot_indices[i], ourSVD_FLops[i]), textcoords="offset points", xytext=(10,5), ha='center')
    elif i == len(x) - 1:
        ax.annotate(f'{cuSOLVERSVDx[i]:.2f}x', (x_plot_indices[i], ourSVD_FLops[i]), textcoords="offset points", xytext=(-10,-15), ha='center')
    else:
        ax.annotate(f'{cuSOLVERSVDx[i]:.2f}x', (x_plot_indices[i], ourSVD_FLops[i]), textcoords="offset points", xytext=(0,5), ha='center')


for i in range(len(x)):
    if i == 0:
        ax.annotate(f'{MAGMASVDx[i]:.2f}x', (x_plot_indices[i], MAGMASVD_FLops[i]), textcoords="offset points", xytext=(10,-11), ha='center')
    else:
        ax.annotate(f'{MAGMASVDx[i]:.2f}x', (x_plot_indices[i], MAGMASVD_FLops[i]), textcoords="offset points", xytext=(0,-14), ha='center')



# 添加一些文本标签
ax.set_xlabel('Matrix Size (nxn)')
ax.set_ylabel('TFLOPs')

legend = ax.legend()


# 设置 X 轴的刻度标签
ax.set_xticks(x_plot_indices)
ax.set_xticklabels(labels)

# 自动调整子图参数，使标签和数字能够完全显示
plt.tight_layout()

# 保存折线图到文件
plt.savefig('svd_pef_line_fp32.png')
plt.savefig('svd_pef_line_fp32.pdf')

# 显示折线图
plt.show()
import matplotlib.pyplot as plt
import numpy as np

import pandas as pd

plt.rcParams.update({'font.size': 16})

# 示例数据
x = [1024, 2048, 4096, 8192, 16384, 32768]
labels = ['1024','2048','4096','8192', '16384', '32768']

ourEVD_file = '../data/tmp/cusolverDGeSVD.xlsx'
df = pd.read_excel(ourEVD_file, engine='openpyxl')    
cuSOLVERSVD = df['cusolverGeSVD time'].values/1000

print("cuSOLVERSVD:", cuSOLVERSVD)

cuSOLVERSVD_FLops = 8.0/3.0 * 1.0e-12 * (np.array(x)**3) / cuSOLVERSVD


MAGMASVD_file = '../data/tmp/magma_dgesvd.xlsx'
df = pd.read_excel(MAGMASVD_file, engine='openpyxl')    
MAGMASVD = df['total(s)'].values/1000

print("MAGMASVD:", MAGMASVD)

MAGMASVD_FLops = 8.0/3.0 * 1.0e-12 * (np.array(x)**3) / MAGMASVD


ourSVD_file = '../data/tmp/ourSVD.xlsx'
df = pd.read_excel(ourSVD_file, engine='openpyxl')    
ourSVD = df['SVD_time'].values/1000

print("ourSVD:", ourSVD)

ourSVD_FLops = 8.0/3.0 * 1.0e-12 * (np.array(x)**3) / ourSVD


cuSOLVERSVDx = cuSOLVERSVD / ourSVD

MAGMASVDx = cuSOLVERSVD / MAGMASVD

x_plot_indices = np.arange(len(x)) # 为绘图和刻度创建均匀间隔的索引

# 创建一个包含 3 条折线的图形
fig, ax = plt.subplots()


ax.plot(x_plot_indices, cuSOLVERSVD_FLops, label='cuSOLVER FP64 SVD', color='#6b7eb9',marker='s', markersize=2)

ax.plot(x_plot_indices, ourSVD_FLops, label='Proposed FP64 SVD', color='#fea040', marker='s', markersize=2)

ax.plot(x_plot_indices, MAGMASVD_FLops, label='MAGMA FP64 SVD', color='#9467bd', marker='s', markersize=2)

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


ax.set_xlabel('Matrix Size (nxn)')
ax.set_ylabel('TFLOPs')
# plt.title('Line Chart with 5 Lines')
legend = ax.legend()

# 修改图例句柄，移除标记
if legend:
    for handle in legend.legend_handles:
        if isinstance(handle, plt.Line2D): # 确保是线条类型的句柄
            handle.set_marker('None') # 移除图例中的标记
            

# 设置 X 轴的刻度标签
ax.set_xticks(x_plot_indices)
ax.set_xticklabels(labels)

# 自动调整子图参数，使标签和数字能够完全显示
plt.tight_layout()

# 保存折线图到文件
plt.savefig('svd_pef_line.png')
plt.savefig('svd_pef_line.pdf')

# 显示折线图
plt.show()
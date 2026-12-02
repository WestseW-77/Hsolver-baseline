# 博士论文“面向异构系统的稠密矩阵特征值奇异值分解算法研究”对应的的第三章、第四章代码

# build
cmake -B bulid -S .
cmake --build build/ -j

# test
./bulid/src/EVD/myEVD {n} 32 1024 (e.g. ./bulid/src/EVD/myEVD 16384 32 1024) 


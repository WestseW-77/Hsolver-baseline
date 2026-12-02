import pandas as pd
import subprocess
import re
import datetime
import os

n_values = [str(1024 * (2**i)) for i in range(6)]


print(n_values)

# Create an empty DataFrame for storing all results
all_results = pd.DataFrame()


# For every combination of param1 and param3
for n in n_values:
    # 调用C++可执行文件

    result = subprocess.check_output(f"../../build/src/SVD/my_useEVD_SVD_useLAPACKDC {n} {n} 32 1024", shell=True)

    # The output is in bytes, decode it to string
    result = result.decode("utf-8")

    # 使用正则表达式抽取需要的数据        

    computeA_AT = re.search('Compute A \d+x\d+ takes (\d+.\d+)', result).group(1)
    SBR_time = re.search('sy2sb \d+x\d+ takes (\d+.\d+)', result).group(1)
    BC_time = re.search('Bugle chasing \d+x\d+ takes (\d+.\d+)', result).group(1)

    DC_time = re.search('Divide and Conquer \d+x\d+ takes (\d+.\d+)', result).group(1)
    
    
    BRD_time = (float)(SBR_time) + float(BC_time)
    
    Total_time = (float)(SBR_time) + float(BC_time) + float(DC_time) 


    print(' n:', n)
    print('  Compute A_AT time:', computeA_AT, 'ms')
    print('  SBR time:', SBR_time, 'ms')
    print('  Bugle chasing time:', BC_time, 'ms')
    print('  BRD time:', BRD_time, 'ms')
    print('  DC:', DC_time, 'ms')
    print('  Total_time:', Total_time, 'ms')
    

    print()

    # Save the result in a dictionary
    data = {
        'n': n,

        'Compute A_AT time(ms)': computeA_AT,
        'SBR time(s)': SBR_time,
        'Bugle chasing time(ms)': BC_time,

        'BRD time(ms)': BRD_time,
        'DC_time(ms)': DC_time,
        'Total_time(ms)': Total_time
    }

    # Convert the dictionary to a DataFrame and append it to the all_results DataFrame
    all_results = all_results._append(pd.DataFrame(data, index=[0]), ignore_index=True)


# 获取当前的日期和时间
now = datetime.datetime.now()

# 将日期和时间格式化为您想要的格式，例如：年-月-日_时-分
filename = now.strftime('tmp/ourEVD4SVD')

# 将数据框写入 Excel 文件，并将文件名设为我们刚刚格式化的时间
all_results.to_excel(f'{filename}.xlsx', index=False)
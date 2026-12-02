import pandas as pd
import subprocess
import re
import datetime
import os

# Set the environment variable
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"


n_values = [str(1024 * (2**i)) for i in range(6)]

print(n_values)

# Create an empty DataFrame for storing all results
all_results = pd.DataFrame()

# For every combination of param1 and param3
for n in n_values:
    # 调用C++可执行文件

    # Now run the shell command and get the output
    result = subprocess.check_output(f"/home/wanghs/hpc/testBaseline/magma-2.9.0/testing/testing_dgesvd -n {n} -JN", shell=True)
    

    # The output is in bytes, decode it to string
    result = result.decode("utf-8")

    # 使用正则表达式抽取需要的数据        
    
    total = re.search(r'time:\s*([\d.]+)', result).group(1)

   
    print(' n:', n)
    print('dgesvd total:', total, 's')
    print()

    # Save the result in a dictionary
    data = {
        'n': n,
        'total(s)': total,
    }

    # Convert the dictionary to a DataFrame and append it to the all_results DataFrame
    all_results = all_results._append(pd.DataFrame(data, index=[0]), ignore_index=True)

# 获取当前的日期和时间
now = datetime.datetime.now()

# 将日期和时间格式化为您想要的格式，例如：年-月-日_时-分
filename = now.strftime('tmp/magma_dgesvd')

# 将数据框写入 Excel 文件，并将文件名设为我们刚刚格式化的时间
all_results.to_excel(f'{filename}.xlsx', index=False)
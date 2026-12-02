import pandas as pd
import subprocess
import re
import datetime
import os
import numpy as np

# for double 

n_values = [str(1024 * (2**i)) for i in range(6)]

print(n_values)

testCase_values = ['0']
print(testCase_values)



# Create an empty DataFrame for storing all results
all_results = pd.DataFrame()


# For every combination of param1 and param3
for testCase in testCase_values:
    for n in n_values:
        # 调用C++可执行文件

        result = subprocess.check_output(f"../../build/benchmark/cusolverGeSVD_benchmark {n} {n} {testCase}", shell=True)
        

        # The output is in bytes, decode it to string
        result = result.decode("utf-8")

        # 使用正则表达式抽取需要的数据        

        GeSVD_time = re.search('Benchmark cusolverGeSVD \d+x\d+ takes (\d+.\d+)', result).group(1)
        GeSVD_tflops = re.search('Benchmark cusolverGeSVD \d+x\d+ takes \d+.\d+ ms, tflops is (\d+.\d+)', result).group(1)

    
        print(' case:', testCase)
        print(' m=n:', n)
        print('  GeSVD time:', GeSVD_time, 'ms')
        print('  GeSVD tflops:', GeSVD_tflops, 'tflops')
        print()

        # Save the result in a dictionary
        data = {
            'case': testCase,
            'm=n': n,
            'cusolverGeSVD time': GeSVD_time,
            'GeSVD tflops': GeSVD_tflops,
        }

        # Convert the dictionary to a DataFrame and append it to the all_results DataFrame
        all_results = all_results._append(pd.DataFrame(data, index=[0]), ignore_index=True)




# 获取当前的日期和时间
now = datetime.datetime.now()

# 将日期和时间格式化为您想要的格式，例如：年-月-日_时-分
filename = now.strftime('tmp/cusolverDGeSVD')

# 将数据框写入 Excel 文件，并将文件名设为我们刚刚格式化的时间
all_results.to_excel(f'{filename}.xlsx', index=False)
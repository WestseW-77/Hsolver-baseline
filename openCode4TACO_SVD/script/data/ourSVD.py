import pandas as pd
import subprocess
import re
import datetime


mn_values = [str(1024 * (2**i)) for i in range(6)]
print(mn_values)

# Static value for param2

nb_values = ['1024']

b_values = ['32']

# datatype_values = ['1','2']
datatype_values = ['2']

# Create an empty DataFrame for storing all results
all_results = pd.DataFrame()

# 获取当前的日期和时间
now = datetime.datetime.now()

# 将日期和时间格式化为您想要的格式，例如：年-月-日_时-分
filename = now.strftime('tmp/ourSVD')


# For every combination of param1 and param3
for datatype in datatype_values:
    for b in b_values:
        for nb in nb_values:
            for mn in mn_values:

                # 调用C++可执行文件
                result = subprocess.check_output(f"../../build/src/SVD/my_SVD_2Side_SBR_V4 {mn} {mn} {b} {nb} {datatype}", shell=True)
        
                # The output is in bytes, decode it to string
                result = result.decode("utf-8")

                # 使用正则表达式抽取需要的数据
                SBR_time = re.search('My SBR\(acculumate\) aglorithim size \d+x\d+ takes (\d+.\d+)', result).group(1)
                BC_time = re.search('My BC size \d+x\d+ takes (\d+.\d+)', result).group(1)
                DC_time = re.search('Lapack DC size \d+x\d+ takes (\d+.\d+)', result).group(1)
                brd_time = re.search('My SBR\+BC size \d+x\d+ takes (\d+.\d+)', result).group(1)
                SVD_time = re.search('SVD size \d+x\d+ takes (\d+.\d+)', result).group(1)
                
                
                print('datatype:', datatype, ' nb:', nb, ' b:', b, ' mn:', mn)
                print('  SBR_time:', SBR_time, 'ms')
                print('  BC_time:', BC_time, 'ms')
                print('  DC_time:', DC_time, 'ms')
                print('  brd_time:', brd_time, 'ms')
                print('  SVD_time: ', SVD_time, 'ms')
                print()

                # Save the result in a dictionary
                data = {
                    'n': mn,
                    'datatype': datatype,
                    'nb': nb,
                    'b': b,
                    'mn': mn,
                    'SBR_time': SBR_time,
                    'BC_time': BC_time,
                    'DC_time': DC_time,
                    'brd_time': brd_time,
                    'SVD_time': SVD_time
                }

                # Convert the dictionary to a DataFrame and append it to the all_results DataFrame
                all_results = all_results._append(pd.DataFrame(data, index=[0]), ignore_index=True)




# 将数据框写入 Excel 文件，并将文件名设为我们刚刚格式化的时间
all_results.to_excel(f'{filename}.xlsx', index=False)
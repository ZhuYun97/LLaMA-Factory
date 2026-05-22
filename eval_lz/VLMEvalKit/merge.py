import json
import os
import csv
import pandas as pd
import glob
import sys

# 需要在汇总时乘以100的benchmark
scale_by_100 = {
    "CV-Bench-2D",
    "CV-Bench-3D",
    "Dynamath",
    "MMMU_VAL",
    "MMMU_DEV",
    "SEEDBench2",
    "MMBench_DEV_EN_V11",
    "RealWorldQA",
    "MMStar",
    "CharXiv_reasoning_val",
    "CharXiv_descriptive_val",
    "AI2D",
    "ScienceQA",
}


# 数据集配置信息
res_dict = {
    "CV-Bench-2D": ("CV-Bench-2D_acc.csv", 1, 3),
    "CV-Bench-3D": ("CV-Bench-3D_acc.csv", 1, 1),
    "MathVista_MINI": ("MathVista_MINI_gpt-4o-mini_score.csv", 1, 5),  
    "MathVision_MINI": ("MathVision_MINI_gpt-4o-mini_score.csv", 1, 5),  
    "MathVerse_MINI": ("MathVerse_MINI_gpt-4o-mini_score.csv", 1, 5),             # (1,0) -> (5,0) 的均值
    "Dynamath": ("Dynamath_gpt-4o-mini_score.csv", 1, 1), 
    "LogicVista": ("LogicVista_gpt4o-mini_score.csv", 1, 3),
    "VisuLogic": ("VisuLogic_exact_matching_acc.csv", 1, 3),
    "AI2D": ("AI2D_TEST_acc.csv", 1, 1),
    "ScienceQA": ("ScienceQA_TEST_acc.csv", 1, 1),
    "SEEDBench2": ("SEEDBench2_acc.csv", 1, 1),
    "MMBench_DEV_EN_V11": ("MMBench_DEV_EN_V11_acc.csv", 1, 1),
    "RealWorldQA": ("RealWorldQA_acc.csv", 1, 1),
    "MMStar": ("MMStar_acc.csv", 1, 1),
    "MMMU_VAL": ("MMMU_DEV_VAL_acc.csv", 1, 1),
    "MMMU_DEV": ("MMMU_DEV_VAL_acc.csv", 2, 1),
    "ChartQA_TEST": ("ChartQA_TEST_acc.csv", 1, 2),
    "OCRBench": ("OCRBench_score.json", 0, 0),
    "CharXiv_reasoning_val": ("CharXiv_reasoning_val_gpt-4o-mini-2024-07-18_acc.csv", 1, 4),
    "CharXiv_descriptive_val": ("CharXiv_descriptive_val_gpt-4o-mini-2024-07-18_acc.csv", 1, 5),
}


def find_file(base_path, file_suffix):
    """
    在base_path目录下查找匹配file_suffix的文件
    """
    pattern = os.path.join(base_path, f"*{file_suffix}")
    matched_files = glob.glob(pattern)
    if matched_files:
        return matched_files[0]  # 返回第一个匹配的文件
    return None


def extract_value(file_path, row_idx, col_idx, benchmark_name):
    """
    从文件中提取指定位置的值
    """
    if file_path is None:
        print(f"警告: {benchmark_name} 的文件未找到")
        return None
    
    try:
        # 处理JSON文件 (OCRBench)
        if file_path.endswith('.json'):
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                # 提取Final Score Norm字段
                if isinstance(data, dict) and 'Final Score Norm' in data:
                    return data['Final Score Norm']
                elif isinstance(data, dict) and 'Final Score' in data:
                    return data['Final Score']
                elif isinstance(data, dict) and 'score' in data:
                    return data['score']
                else:
                    print(f"警告: {benchmark_name} 的JSON格式不符合预期")
                    return None
        
        # 处理CSV文件 (header=None保留所有行，索引从0开始)
        df = pd.read_csv(file_path, header=None)
        
        # MathVerse_MINI特殊处理: 计算(1,0)到(5,0)的均值
        if benchmark_name == "MathVerse_MINI":
            values = []
            for i in range(1, 6):  # 行1到5
                if i < len(df) and 0 < len(df.columns):
                    val = df.iloc[i, 1]
                    try:
                        values.append(float(val))
                    except:
                        print(f"警告: {benchmark_name} 第{i}行第0列的值无法转换为数字: {val}")
            if values:
                return sum(values) / len(values)
            else:
                print(f"警告: {benchmark_name} 无法提取有效值")
                return None
        
        # 常规提取
        if row_idx < len(df) and col_idx < len(df.columns):
            value = df.iloc[row_idx, col_idx]
            return float(value)
        else:
            print(f"警告: {benchmark_name} 的索引超出范围")
            return None
            
    except Exception as e:
        print(f"错误: 处理 {benchmark_name} 时出错: {str(e)}")
        return None


def main(model_name):
    # 根据model name构建路径
    path = f"/share/wulijun/liyu/Test/VLMEvalKit/eval/saves/{model_name}"
    
    # 检查路径是否存在
    if not os.path.exists(path):
        print(f"错误: 路径不存在: {path}")
        return
    
    results = {}
    empty_col_count = 1  # 用于给空列命名
    
    # 定义在哪些benchmark后面插入空列
    insert_empty_after = ["CV-Bench-3D", "ScienceQA", "MMMU_DEV"]
    
    # 第一列：添加"benchmark"标题和model name
    results["第一列"] = model_name  # 这一列第一行显示model name
    
    # 按照res_dict的顺序提取结果
    for benchmark_name, (file_suffix, row_idx, col_idx) in res_dict.items():
        print(f"正在处理: {benchmark_name}")
        
        # 查找匹配的文件
        file_path = find_file(path, file_suffix)
        if file_path:
            print(f"  找到文件: {file_path}")
        else:
            print(f"  警告: 未找到匹配 {file_suffix} 的文件")
        
        # 提取值
        value = extract_value(file_path, row_idx, col_idx, benchmark_name)
        
        # 如果需要乘以100
        if value is not None and benchmark_name in scale_by_100:
            value = value * 100
        
        # 横向存储：benchmark名称作为列名
        results[benchmark_name] = value if value is not None else "N/A"
        
        # 在指定的benchmark后面插入空列（使用空格数量不同来区分）
        if benchmark_name in insert_empty_after:
            results[" " * empty_col_count] = ""  # 插入空列，使用不同数量的空格作为列名
            empty_col_count += 1
    
    # 创建横向DataFrame（一行数据）
    df_results = pd.DataFrame([results])
    
    # 将第一列的列名改为"benchmark"
    df_results.rename(columns={"第一列": "benchmark"}, inplace=True)
    
    # 输出文件保存到path目录下
    output_file = os.path.join(path, f"all_merge.xlsx")
    
    df_results.to_excel(output_file, index=False)
    print(f"\n结果已保存到: {output_file}")
    print("\n汇总结果:")
    print(df_results.to_string(index=False))


if __name__ == "__main__":
    # 检查命令行参数
    if len(sys.argv) < 2:
        print("用法: python merge.py <model_name>")
        print("示例: python merge.py final_sci_math_10k")
        sys.exit(1)
    
    model_name = sys.argv[1]
    main(model_name)


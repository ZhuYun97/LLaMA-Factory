#!/bin/bash

#=======================================================================
# SBATCH 资源配置
#=======================================================================
# 1. 指定分区（队列）
#SBATCH -p belt_road
# 2. 为作业数组中的 *每一个* 任务申请 8 个 GPU
#SBATCH --gres=gpu:8
# 3. 指定配额类型
#SBATCH --quotatype=reserved
# 4. 定义作业数组：索引从 0 到 5（总共 6 个任务）
#    这将为 datasets 数组中的每个元素启动一个任务
#SBATCH --array=0-21
# 5. (可选) 为作业命名
#SBATCH --job-name=sft
# 6. (可选) 指定日志输出路径
#    %A 代表作业ID, %a 代表作业数组的任务ID
#    请确保 'logs' 目录已存在，或者移除这两行
#SBATCH --output=logs/process_%A_%a.out
#SBATCH --error=logs/process_%A_%a.err

#=======================================================================
# 脚本执行逻辑
#=======================================================================

echo "========================================================="
echo "Starting Slurm Job Array Task"
echo "Job ID: $SLURM_JOB_ID"
echo "Array Job ID: $SLURM_ARRAY_JOB_ID"
echo "Array Task ID: $SLURM_ARRAY_TASK_ID"
echo "========================================================="

# 1. 定义数据集数组（与您的原脚本一致）
# datasets=("ai2d_distilled" "euclid_distilled" "geo170k_distilled" "geometry3k_distilled" "mmopenr1_distilled" "sqa_distilled" "tqa_distilled" "visualsphinx_distilled" "visualwebinstruct_distilled")
# datasets=("gameqa_distilled" "mmr1_distilled")
# datasets=("wemathstandard_distilled_filtered_one" "ai2d_distilled_filtered_one" "bmmr_distilled_filtered_one" "gameqa_distilled_filtered_one" "llavacot_distilled_filtered_one" "MMK12_distilled_filtered_one" "mmr1_distilled_200k_filtered_one" "puzzleqa_distilled_filtered_one" "raven_distilled_filtered_one" "virl_distilled_filtered_one" "zebra_distilled_filtered_one")
datasets=("ai2d_distilled_filtered_one_matched" "bmmr_distilled_filtered_one_matched" "euclid30k_distilled_filtered_one_matched" "gameqa_distilled_filtered_one_matched" "geo170k_distilled_filtered_one_matched" "geometry3k_distilled_filtered_one_matched" "llavacot_distilled_filtered_one_matched" "MMK12_distilled_filtered_one_matched" "mmopenr1_distilled_filtered_one_matched" "mmr1_distilled_filtered_one_matched" "puzzleqa_distilled_filtered_one_matched" "raven_distilled_filtered_one_matched" "sqa_distilled_filtered_one_matched" "tqa_distilled_filtered_one_matched" "virl_distilled_filtered_one_matched" "visualsphinx_distilled_filtered_one_matched" "visualwebinstruct_distilled_filtered_one_matched" "walton_distilled_filtered_one_matched" "wemathpro_distilled_filtered_one_matched" "wemathsft_distilled_filtered_one_matched" "wemathstandard_distilled_filtered_one_matched" "zebra_distilled_filtered_one_matched")

# 3. **核心部分：**
#    使用 Slurm 提供的环境变量 $SLURM_ARRAY_TASK_ID
#    作为 bash 数组的索引，来获取此任务应处理的数据集。
TASK_ID=$SLURM_ARRAY_TASK_ID
dataset=${datasets[$TASK_ID]}

echo "Processing dataset: $dataset (Task ID: $TASK_ID)"

# 4. 构建特定于此任务的文件路径
CONFIG_FILE="examples/train_full/${dataset}.yaml"

# 5. 检查输入文件
if [ ! -f "$CONFIG_FILE" ]; then
  echo "Error: Input file $CONFIG_FILE does not exist for dataset $dataset."
  exit 1
fi

# 6. 运行处理命令
#    注意：这里不再需要 srun，因为 sbatch 已经为我们
#    的 apptainer 命令分配了 --gres=gpu:8 资源。
llamafactory-cli train $CONFIG_FILE

sleep 3

echo "Successfully finished processing dataset: $dataset"
echo "========================================================="
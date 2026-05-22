#!/bin/bash

datasets=("wemathstandard_distilled_filtered_one" "ai2d_12k_distilled_filtered_one" "BMMR_distilled_filtered_one" "gameqa_distilled_filtered_one" "llavacot_distilled_filtered_one" "MMK12_distilled_filtered_one" "mmr1_distilled_200k_filtered_one" "puzzleqa_distilled_filtered_one" "raven_distilled_filtered_one" "virl_distilled_filtered_one" "zebra_distilled_filtered_one")

count=0
mkdir -p logs

echo "注意：请确保在【登录节点】运行此脚本，不要在 srun/sbatch 交互式会话中运行，否则会导致资源冲突。"

for dataset in "${datasets[@]}"; do
    ((count++))
    MODEL_PATH="/mnt/dhwfile/raise/user/zhuyun/LLaMA-Factory/saves/qwen3vl-8b/full/${dataset}_12288_1e-5"

    if [ ! -d "$MODEL_PATH" ]; then
        echo "Warning: Path $MODEL_PATH not found."
        continue
    fi

    echo "Submitting dataset ($count/11): $dataset"

    # 1. 后台运行
    # 2. 将每个任务的 master log 重定向到不同文件，方便排查上面修改后的报错信息
    bash infer_eval.sh "$MODEL_PATH" > "eval_logs/${dataset}_master.log" 2>&1 &
    
    # 关键修改：每提交一个任务，暂停 5-10 秒，让 Slurm 喘口气，避免文件系统或调度器拥堵
    sleep 5
done

echo "All tasks submitted. Waiting..."
wait
echo "Done."
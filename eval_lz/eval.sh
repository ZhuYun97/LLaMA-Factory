#!/bin/bash
export DATASET=ChartQA_TEST
export CLUSTER=belt_road
export MODEL_NAME=/mnt/dhwfile/liuzheng/mathrl/ChartDiff/LLaMA-Factory/saves/chartdiff_qa/qwen3-8b/sft

mkdir -p server_logs
mkdir -p distill_logs

srun -p $CLUSTER --gres=gpu:0 -w SH-IDCA1404-10-140-54-22 \
    bash -c '
        echo "Starting vllm eval job"

        nodes=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
            
        if [ "$CLUSTER" = "belt_road" ]; then
            PREFIX="SH-IDCA1404-"
        else
            PREFIX="SH-IDC1-"
        fi
            
        head_ip=$(echo "$nodes" | head -1 | sed "s/^${PREFIX}//" | tr "-" ".")
            
        echo "Head node IP: $head_ip"

        apptainer exec --nv --cleanenv --bind /share:/share,/mnt:/mnt \
            --bind /mnt/dhwfile/liuzheng/mathrl/ChartDiff/eval/VLMEvalKit:/opt/VLMEvalKit \
            --env LMUData="/share/wulijun/liyu/LMUData/oda" \
            /mnt/dhwfile/raise/user/caimengzhang/env/vmleval.sif \
            python run.py --datasets $DATASET --model_name $MODEL_NAME --url $head_ip 2>&1 | tee "distill_logs/${head_ip}.log"
    '
#!/bin/bash
export DATASET=$1
export CLUSTER=belt_road
export MODEL_NAME=/mnt/dhwfile/liuzheng/mathrl/ChartDiff/LLaMA-Factory/saves/chartdiff_qa/qwen3-8b/sft

mkdir -p server_logs
mkdir -p distill_logs

srun -p $CLUSTER --gres=gpu:8 --job-name=vllm_eval --time=1440 -x SH-IDCA1404-10-140-54-118,SH-IDCA1404-10-140-54-3,SH-IDCA1404-10-140-54-49 \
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
                /mnt/dhwfile/raise/user/wangxiaoyang/apptainer-image/vllm-cu128.sif \
                vllm serve $MODEL_NAME \
                --max-model-len 128000 --tensor-parallel-size 8 \
                --limit-mm-per-prompt.video 0 \
                --gpu-memory-utilization 0.8 --enable-chunked-prefill \
                --max-num-seqs 512 \
                2>&1 | tee server_logs/${head_ip}.log
        '
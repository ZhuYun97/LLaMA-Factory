#!/bin/bash
export DATASET=MMMU_DEV_VAL,Dynamath,MathVista_MINI,MathVision_MINI,MathVerse_MINI,CharXiv_descriptive_val,CharXiv_reasoning_val,LogicVista,VisuLogic,AI2D_TEST,ScienceQA_TEST,ChartQA_TEST,OCRBench,RealWorldQA
# export DATASET=$1
export CLUSTER=raise
export MODEL_NAME=/mnt/dhwfile/liuzheng/Qwen3/Qwen3-VL-8B-Instruct
export MODEL_BASENAME=$(basename $MODEL_NAME)

mkdir -p server_logs
mkdir -p distill_logs

srun -p $CLUSTER --gres=gpu:0 --quotatype=spot --job-name=vllm_eval --time=1440 -w SH-IDC1-10-140-37-8 -x SH-IDCA1404-10-140-54-118,SH-IDCA1404-10-140-54-3 \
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
            --max-model-len 32768 --tensor-parallel-size 8 \
            --limit-mm-per-prompt.video 0 \
            --gpu-memory-utilization 0.8 --enable-chunked-prefill \
            --max-num-seqs 512 \
            2>&1 | tee server_logs/${MODEL_BASENAME}.log &

        echo "Waiting for vLLM service to start..."

        TIMEOUT=600
        ELAPSED=0
        INTERVAL=20

        while [ $ELAPSED -lt $TIMEOUT ]; do
            if grep -q "Application startup complete." server_logs/${MODEL_BASENAME}.log 2>/dev/null; then
                echo "vLLM service started successfully!"
                break
            fi
            sleep $INTERVAL
            ELAPSED=$((ELAPSED + INTERVAL))
            echo "Waited ${ELAPSED}s..."
        done

        if [ $ELAPSED -lt $TIMEOUT ]; then
            apptainer exec --nv --cleanenv --bind /share:/share,/mnt:/mnt \
            --bind /mnt/dhwfile/liuzheng/mathrl/ChartDiff/eval/VLMEvalKit:/opt/VLMEvalKit \
            --env LMUData="/share/wulijun/liyu/LMUData/oda" \
            /mnt/dhwfile/raise/user/caimengzhang/env/vmleval.sif \
            python run_baseline.py --datasets $DATASET --model_name $MODEL_NAME --url $head_ip 2>&1 | tee "distill_logs/${MODEL_BASENAME}.log"
        fi
    '
#!/bin/bash
# ==========================================
# 1. 接收命令行参数 MODEL_NAME
# ==========================================
if [ -z "$1" ]; then
    echo "Error: MODEL_NAME not provided."
    echo "Usage: bash $0 <path_to_model>"
    exit 1
fi

export MODEL_NAME="$1"

# ==========================================
# 2. 设置其他环境变量
# ==========================================
# export DATASET=MMMU_DEV_VAL,Dynamath,MathVista_MINI,MathVision,MathVerse_MINI,CharXiv_descriptive_val,CharXiv_reasoning_val,LogicVista,VisuLogic,AI2D_TEST,ScienceQA_TEST,ChartQA_TEST,OCRBench,RealWorldQA
# export DATASET=MMMU_DEV_VAL,Dynamath,MathVista_MINI,MathVision,MathVerse_MINI,CharXiv_descriptive_val,CharXiv_reasoning_val,LogicVista,VisuLogic,AI2D_TEST,ScienceQA_TEST,ChartQA_TEST,OCRBench,RealWorldQA,MMBench_DEV_EN_V11,MMStar,SEEDBench2
# export DATASET=MMBench_DEV_EN_V11,MMStar,SEEDBench2
export DATASET=CountBenchQA
export CLUSTER=raise

# 根据传入的路径生成 BASENAME
export MODEL_BASENAME=$(basename "$MODEL_NAME")

# 创建日志目录
mkdir -p server_logs
mkdir -p distill_logs

# ==========================================
# 3. 提交任务
# ==========================================
# 注意：srun 默认会把当前环境变量(export的变量)传递给计算节点，
# 所以内部 bash -c 中的 $MODEL_NAME 会正确读取到上面定义的值。

srun -p $CLUSTER --gres=gpu:8 --job-name=vllm_eval --time=1440 -x SH-IDCA1404-10-140-54-118,SH-IDCA1404-10-140-54-3 \
    bash -c '
        echo "Starting vllm eval job"
        echo "Model Path: $MODEL_NAME"
        echo "Model Basename: $MODEL_BASENAME"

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
            --max-model-len 65536 --tensor-parallel-size 8 \
            --limit-mm-per-prompt.video 0 \
            --gpu-memory-utilization 0.8 --enable-chunked-prefill \
            --max-num-seqs 512 \
            2>&1 | tee server_logs/${MODEL_BASENAME}.log &

        echo "Waiting for vLLM service to start..."

        TIMEOUT=600
        ELAPSED=0
        INTERVAL=20

        # 循环检查日志中是否出现启动成功标志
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
            python run.py --datasets $DATASET --model_name $MODEL_NAME --url $head_ip 2>&1 | tee "distill_logs/${MODEL_BASENAME}.log"
        else
            echo "Error: vLLM failed to start within $TIMEOUT seconds."
            # 可以选择在这里 kill 掉后台的 vllm 进程，或者让作业结束自动清理
        fi
    '


API_NPROC=64
USER_NAME=zhuyun
export OMP_NUM_THREADS=2
PARTITION=belt_road
QUOTA_TYPE=reserved
GPUS_PER_NODE=4

mkdir -p verify_logs
srun -p ${PARTITION} --quotatype=${QUOTA_TYPE} --gres=gpu:${GPUS_PER_NODE} -x SH-IDCA1404-10-140-54-67,SH-IDCA1404-10-140-54-3 \
    python verify_new.py --model_name $MODEL_NAME --tensor_parallel_size ${GPUS_PER_NODE} 2>&1 | tee verify_logs/${MODEL_BASENAME}.log

python cal.py ./outputs/$MODEL_BASENAME
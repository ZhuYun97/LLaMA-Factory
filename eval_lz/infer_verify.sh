#!/bin/bash

# ==========================================
# 0. 全局设置 & 参数检查
# ==========================================

# 检查是否传入 MODEL_NAME
if [ -z "$1" ]; then
    echo "Error: MODEL_NAME not provided."
    echo "Usage: bash $0 <path_to_model>"
    exit 1
fi

export MODEL_NAME="$1"
export MODEL_BASENAME=$(basename "$MODEL_NAME")

# 创建所有需要的日志目录
mkdir -p server_logs
mkdir -p distill_logs
mkdir -p verify_logs

echo "========================================================"
echo "Job Task: Inference and Verification"
echo "Model: $MODEL_NAME"
echo "Basename: $MODEL_BASENAME"
echo "========================================================"

# ==========================================
# 1. 推理阶段 (Inference)
#    资源: 8 GPU, 分区: raise
# ==========================================

echo ""
echo ">>> [Step 1/2] Starting Inference (vLLM + Generation)..."

# 设置推理阶段专用的环境变量
export DATASET=MMMU_DEV_VAL,Dynamath,MathVista_MINI,MathVision_MINI,MathVerse_MINI,CharXiv_descriptive_val,CharXiv_reasoning_val,LogicVista,VisuLogic,AI2D_TEST,ScienceQA_TEST,ChartQA_TEST,OCRBench,RealWorldQA
export CLUSTER_INF=raise

# 注意：这里使用 srun 提交推理任务。脚本会阻塞在这里直到推理结束。
srun -p $CLUSTER_INF --gres=gpu:8 --job-name=vllm_eval --time=1440 -x SH-IDCA1404-10-140-54-118,SH-IDCA1404-10-140-54-3 \
    bash -c '
        echo "Starting vllm eval job on $(hostname)"
        
        # 获取 Head Node IP
        nodes=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
        if [ "$CLUSTER_INF" = "belt_road" ]; then
            PREFIX="SH-IDCA1404-"
        else
            PREFIX="SH-IDC1-"
        fi
        head_ip=$(echo "$nodes" | head -1 | sed "s/^${PREFIX}//" | tr "-" ".")
        echo "Head node IP: $head_ip"

        # 1.1 启动 vLLM 服务 (后台运行)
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

        vllm_pid=$!
        echo "vLLM service started with PID $vllm_pid. Waiting for readiness..."

        # 1.2 等待服务就绪
        TIMEOUT=600
        ELAPSED=0
        INTERVAL=20
        READY=0

        while [ $ELAPSED -lt $TIMEOUT ]; do
            if grep -q "Application startup complete." server_logs/${MODEL_BASENAME}.log 2>/dev/null; then
                echo "vLLM service started successfully!"
                READY=1
                break
            fi
            sleep $INTERVAL
            ELAPSED=$((ELAPSED + INTERVAL))
            echo "Waited ${ELAPSED}s..."
        done

        # 1.3 如果就绪，运行推理客户端
        if [ $READY -eq 1 ]; then
            apptainer exec --nv --cleanenv --bind /share:/share,/mnt:/mnt \
            --bind /mnt/dhwfile/liuzheng/mathrl/ChartDiff/eval/VLMEvalKit:/opt/VLMEvalKit \
            --env LMUData="/share/wulijun/liyu/LMUData/oda" \
            /mnt/dhwfile/raise/user/caimengzhang/env/vmleval.sif \
            python run.py --datasets $DATASET --model_name $MODEL_NAME --url $head_ip 2>&1 | tee "distill_logs/${MODEL_BASENAME}.log"
            
            EXIT_CODE=$?
        else
            echo "Error: vLLM failed to start within $TIMEOUT seconds."
            EXIT_CODE=1
        fi

        # 清理后台进程 (vLLM)
        kill $vllm_pid 2>/dev/null
        exit $EXIT_CODE
    '

# 检查推理步骤的退出码
if [ $? -ne 0 ]; then
    echo "Error: Inference step failed. Stopping verification."
    exit 1
fi

echo ">>> Inference Step Completed Successfully."

# ==========================================
# 2. 验证阶段 (Verification)
#    资源: 4 GPU, 分区: belt_road
# ==========================================

echo ""
echo ">>> [Step 2/2] Starting Verification..."

# 设置验证阶段专用的环境变量
export API_NPROC=64
export OMP_NUM_THREADS=2
PARTITION_VERIFY=belt_road
QUOTA_TYPE=reserved
GPUS_PER_NODE=4

# 提交验证任务
# 注意：这里直接使用 python verify.py。如果验证脚本也需要特定的 Apptainer 环境，请在此处添加 apptainer exec ...
srun -p ${PARTITION_VERIFY} --quotatype=${QUOTA_TYPE} --gres=gpu:${GPUS_PER_NODE} -x SH-IDCA1404-10-140-54-67,SH-IDCA1404-10-140-54-3 \
    python verify.py --model_name $MODEL_NAME --tensor_parallel_size ${GPUS_PER_NODE} 2>&1 | tee verify_logs/${MODEL_BASENAME}.log

echo ">>> All steps completed."
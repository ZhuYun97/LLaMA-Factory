#!/bin/bash

# 只接收MODEL_PATH为外部传入的参数，并根据MODEL_PATH获取模型名称
MODEL_PATH=$1

if [ -z "$MODEL_PATH" ]; then
    echo "用法: $0 <MODEL_PATH>"
    exit 1
fi


echo "模型路径: ${MODEL_PATH}"
MODEL_NAME=$(basename "$MODEL_PATH")
echo "模型名称: ${MODEL_NAME}"

PARTITION=raise # raise | belt_road
QUOTA_TYPE=auto # auto | spot | reserved
GPUS_PER_NODE=8

DATE=$(date +%Y%m%d%H%M%S)
START_TIME=$(date +%s)
START_TIME_DISPLAY=$(date '+%Y-%m-%d %H:%M:%S')
VLLM_LOG_FILE=./logs/${DATE}_${MODEL_NAME}_vllm.log
VLLM_JOB_NAME=vllm_${MODEL_NAME}

echo "========================================"
echo "  启动评测流水线（Evaluation Pipeline）"
echo "========================================"
echo "模型名称: ${MODEL_NAME}"
echo "模型路径: ${MODEL_PATH}"
echo "日期: $(date '+%Y-%m-%d %H:%M:%S')"
echo "日志时间戳: ${DATE}"
echo "========================================"
echo ""

# Start VLLM server and capture job ID
# vllm serve ${MODEL_PATH} --enable-prefix-caching --enable-chunked-prefill --disable-mm-preprocessor-cache --data-parallel-size ${GPUS_PER_NODE} --gpu-memory-utilization 0.95 --max-model-len 32768 --served-model-name ${MODEL_NAME} 2>&1)

echo "[$(date '+%Y-%m-%d %H:%M:%S')] [步骤 1/4] 启动 VLLM 服务..."
sleep 5
VLLM_SRUN_OUTPUT=$(srun -p ${PARTITION} --job-name=${VLLM_JOB_NAME} --quotatype=${QUOTA_TYPE} \
    --gres=gpu:${GPUS_PER_NODE}  --cpus-per-task=16  \
    --kill-on-bad-exit=1 --async -o ${VLLM_LOG_FILE} \
    apptainer exec --nv --bind /share:/share,/mnt:/mnt /mnt/dhwfile/raise/user/wangxiaoyang/apptainer-image/vllm-cu128.sif \
    python -m vllm.entrypoints.openai.api_server \
    --model "${MODEL_PATH}" \
    --trust-remote-code \
    --served-model-name ${MODEL_NAME} \
    --tensor-parallel-size 8 \
    --gpu-memory-utilization 0.9 \
    --max-model-len 32768 \
    --dtype bfloat16 \
    --enforce-eager \
    --port 11455 \
    --allowed-local-media-path ./ \
    --disable-log-requests 2>&1)
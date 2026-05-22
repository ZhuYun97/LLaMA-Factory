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

API_NPROC=64
USER_NAME=zhuyun
export OMP_NUM_THREADS=2
PARTITION=raise # raise | belt_road
QUOTA_TYPE=reserved # auto | spot | reserved
GPUS_PER_NODE=8
WORK_PATH=/mnt/dhwfile/raise/user/zhuyun/LLaMA-Factory/eval_results

#source activate vlmeval

#cd /share/wulijun/liyu/Test/VLMEvalKit

DATE=$(date +%Y%m%d%H%M%S)
START_TIME=$(date +%s)
START_TIME_DISPLAY=$(date '+%Y-%m-%d %H:%M:%S')
VLLM_LOG_FILE=${WORK_PATH}/logs/${DATE}_${MODEL_NAME}_vllm.log
VLLM_JOB_NAME=vllm_${MODEL_NAME}
DT=$(date +'%Y%m%d')
EVAL_PATH=${WORK_PATH}/eval/saves/
INFER_PATH=${EVAL_PATH}${MODEL_NAME}/T${DT}_G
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
# VLLM_SRUN_OUTPUT=$(srun -p ${PARTITION} --job-name=${VLLM_JOB_NAME} --quotatype=${QUOTA_TYPE} \
#     --gres=gpu:${GPUS_PER_NODE}  --cpus-per-task=16  \
#     --kill-on-bad-exit=1 --async -o ${VLLM_LOG_FILE} \
#     vllm serve ${MODEL_PATH} --enable-prefix-caching --enable-chunked-prefill --disable-mm-preprocessor-cache --data-parallel-size ${GPUS_PER_NODE} --gpu-memory-utilization 0.95 --max-model-len 32768 --served-model-name ${MODEL_NAME} 2>&1)

VLLM_SRUN_OUTPUT=$(srun -p ${PARTITION} --job-name=${VLLM_JOB_NAME} --quotatype=${QUOTA_TYPE} \
    --gres=gpu:${GPUS_PER_NODE}  --cpus-per-task=16  \
    --kill-on-bad-exit=1 --async -o ${VLLM_LOG_FILE} \
    apptainer exec --nv --cleanenv --bind /share:/share,/mnt:/mnt /mnt/dhwfile/raise/user/wangxiaoyang/apptainer-image/vllm-cu128.sif \
    python -m vllm.entrypoints.openai.api_server \
    --model "${MODEL_PATH}" \
    --trust-remote-code \
    --served-model-name ${MODEL_NAME} \
    --tensor-parallel-size 1 \
    --data-parallel-size ${GPUS_PER_NODE} \
    --max-model-len 32768 \
    --enable-chunked-prefill \
    --gpu-memory-utilization 0.8 \
    --seed 3407 \
    --port 11455 \
    --disable-custom-all-reduce \
    --allowed-local-media-path ./ \
    --enable-prefix-caching 2>&1) 
echo "${VLLM_SRUN_OUTPUT}"

# Extract job ID from srun output
VLLM_JOB_ID=$(echo "${VLLM_SRUN_OUTPUT}" | grep -oP 'job \K[0-9]+' | head -1)

if [ -z "${VLLM_JOB_ID}" ]; then
    echo "错误: 启动 VLLM 服务失败，未获得作业ID，脚本终止。"
    exit 1
fi
echo "VLLM 作业ID: ${VLLM_JOB_ID}"
echo "VLLM 日志: ${VLLM_LOG_FILE}"

# Wait for NODELIST to be available and extract IP address
echo "[$(date '+%Y-%m-%d %H:%M:%S')] 等待节点分配..."
VLLM_IP=""
while [ -z "${VLLM_IP}" ]; do
    sleep 60
    NODELIST=$(squeue -u ${USER_NAME} | grep "^[[:space:]]*${VLLM_JOB_ID}" | awk '{print $NF}')
    if [ -n "${NODELIST}" ] && [[ "${NODELIST}" =~ ^SH- ]]; then
        # Extract IP from NODELIST by taking the last 4 numbers separated by dashes
        VLLM_IP=$(echo "${NODELIST}" | awk -F'-' '{print $(NF-3)"."$(NF-2)"."$(NF-1)"."$NF}')
    fi
done
echo "VLLM 服务IP: ${VLLM_IP}"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] 等待 VLLM 服务启动..."
while true; do
    if grep -q "INFO:     Application startup complete." "${VLLM_LOG_FILE}" 2>/dev/null; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] VLLM 服务已启动"
        break
    fi
    sleep 10
done
echo ""

OUTPUT_FILE=${WORK_PATH}/eval/config/${DATE}_${MODEL_NAME}.json
API_BASE="http://${VLLM_IP}:11455/v1/chat/completions"
echo "API_BASE: ${API_BASE}"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] [步骤 2/4] 生成评测配置文件..."
mkdir -p ${WORK_PATH}/eval/config
cat << EOF > ${OUTPUT_FILE}
{
    "model": {
        "${MODEL_NAME}": {
            "class": "GPT4V",
            "model": "${MODEL_NAME}",
            "key": "sk-123",
            "api_base": "${API_BASE}",
            "temperature": 0,
            "img_detail": "high",
            "retry": 3,
            "timeout": 180000,
            "max_tokens": 30000
        }
    },
    "data": { 
        "CV-Bench-2D": {
            "class": "CVBench",
            "dataset": "CV-Bench-2D"
        },
        "CV-Bench-3D": {
            "class": "CVBench",
            "dataset": "CV-Bench-3D"
        },
        "MathVista_MINI": {
            "class": "MathVista",
            "dataset": "MathVista_MINI"
        },
        "MathVision_MINI": {
            "class": "MathVision",
            "dataset": "MathVision_MINI"
        },
        "MathVerse_MINI": {
            "class": "MathVerse",
            "dataset": "MathVerse_MINI"
        },
        "Dynamath": {
            "class": "Dynamath",
            "dataset": "Dynamath"
        },
        "LogicVista": {
            "class": "LogicVista",
            "dataset": "LogicVista"
        },
        "VisuLogic": {
            "class": "VisuLogic",
            "dataset": "VisuLogic"
        },
        "AI2D_TEST": {
            "class": "ImageMCQDataset",
            "dataset": "AI2D_TEST"
        },
        "ScienceQA_TEST": {
            "class": "ImageMCQDataset",
            "dataset": "ScienceQA_TEST"
        },
        "MMMU_DEV_VAL": {
            "class": "MMMUDataset",
            "dataset": "MMMU_DEV_VAL"
        },
        "SEEDBench2": {
            "class": "ImageMCQDataset",
            "dataset": "SEEDBench2"
        },
        "MMBench_DEV_EN_V11": {
            "class": "ImageMCQDataset",
            "dataset": "MMBench_DEV_EN_V11"
        },
        "RealWorldQA": {
            "class": "ImageMCQDataset",
            "dataset": "RealWorldQA"
        },
        "MMStar": {
            "class": "ImageMCQDataset",
            "dataset": "MMStar"
        },
        "ChartQA_TEST": {
            "class": "ImageVQADataset",
            "dataset": "ChartQA_TEST"
        },
        "OCRBench": {
            "class": "OCRBench",
            "dataset": "OCRBench"
        },
        "InfoVQA_TEST": {
            "class": "ImageVQADataset",
            "dataset": "InfoVQA_TEST"
        },
        "CharXiv_descriptive_val":{
            "class": "CharXiv",
            "dataset": "CharXiv_descriptive_val"
        },
        "CharXiv_reasoning_val": {
            "class": "CharXiv",
            "dataset": "CharXiv_reasoning_val"
        }
    }
}
EOF
echo "配置文件已生成: ${OUTPUT_FILE}"
echo "API Base: ${API_BASE}"


INFER_LOG_FILE=${WORK_PATH}/eval/logs/${DATE}_${MODEL_NAME}_infer.log
INFER_JOB_NAME=infer_${MODEL_NAME}

unset http_proxy; unset https_proxy; unset HTTP_PROXY; unset HTTPS_PROXY

# Start inference job and capture its output to get the job ID
echo ""
echo "[$(date '+%Y-%m-%d %H:%M:%S')] [步骤 3/4] 启动推理作业..."
sleep 5
#export LMUData="/share/wulijun/liyu/LMUData/oda"
export APPTAINER_ENV_LMUData="/share/wulijun/liyu/LMUData/oda"
INFER_SRUN_OUTPUT=$(srun -p ${PARTITION} --job-name=${INFER_JOB_NAME} --quotatype=${QUOTA_TYPE} \
    --gres=gpu:0  --cpus-per-task=96  \
    --kill-on-bad-exit=1 --async -o ${INFER_LOG_FILE} \
    apptainer exec --nv --cleanenv --bind /share:/share,/mnt:/mnt \
    --env LMUData="/share/wulijun/liyu/LMUData/oda" \
    /mnt/dhwfile/raise/user/caimengzhang/env/vmleval.sif \
    python /opt/VLMEvalKit/run.py --config ${OUTPUT_FILE} --work-dir ${EVAL_PATH} --mode infer --reuse --api-nproc ${API_NPROC} 2>&1)

echo "${INFER_SRUN_OUTPUT}"
INFER_JOB_ID=$(echo "${INFER_SRUN_OUTPUT}" | grep -oP 'job \K[0-9]+' | head -1)

if [ -z "${INFER_JOB_ID}" ]; then
    echo "错误: 提交推理作业失败或未获得作业ID，脚本终止。"
    if [ -n "${VLLM_JOB_ID}" ]; then
        echo "正在取消VLLM服务作业 ${VLLM_JOB_ID}..."
        scancel ${VLLM_JOB_ID}
    fi
    exit 1
fi
echo "推理作业ID: ${INFER_JOB_ID}"
echo "推理日志: ${INFER_LOG_FILE}"

# Wait for the inference job to complete
echo "[$(date '+%Y-%m-%d %H:%M:%S')] 等待推理作业 ${INFER_JOB_ID} 完成..."
while [ -n "$(squeue -u ${USER_NAME} -h -j ${INFER_JOB_ID})" ]; do
    sleep 60
done

# Check if job completed successfully (only check first line, remove trailing + if present)
INFER_STATUS=$(sacct -j ${INFER_JOB_ID} --format=State --noheader | head -1 | tr -d ' +')
echo "[$(date '+%Y-%m-%d %H:%M:%S')] 推理作业最终状态: ${INFER_STATUS}"

if [[ "${INFER_STATUS}" != "COMPLETED" ]]; then
    echo "错误: 推理作业执行失败, 状态: ${INFER_STATUS}"
    echo "正在取消VLLM服务作业 ${VLLM_JOB_ID}..."
    scancel ${VLLM_JOB_ID}
    exit 1
fi

echo "[$(date '+%Y-%m-%d %H:%M:%S')] 推理作业 ${INFER_JOB_ID} 已成功完成"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] 正在取消VLLM服务作业 ${VLLM_JOB_ID}..."
scancel ${VLLM_JOB_ID}
echo ""

export http_proxy=http://caimengzhang:8QYw5ZrqDUJ6DTiD4206moXCEvemrPUEUeadOV4PvEji2mNNnCNRi8P747YY@10.1.20.50:23128/ ; export https_proxy=http://caimengzhang:8QYw5ZrqDUJ6DTiD4206moXCEvemrPUEUeadOV4PvEji2mNNnCNRi8P747YY@10.1.20.50:23128/ ; export HTTP_PROXY=http://caimengzhang:8QYw5ZrqDUJ6DTiD4206moXCEvemrPUEUeadOV4PvEji2mNNnCNRi8P747YY@10.1.20.50:23128/ ; export HTTPS_PROXY=http://caimengzhang:8QYw5ZrqDUJ6DTiD4206moXCEvemrPUEUeadOV4PvEji2mNNnCNRi8P747YY@10.1.20.50:23128/

EVAL_LOG_FILE=${WORK_PATH}/eval/logs/${DATE}_${MODEL_NAME}_eval.log
EVAL_JOB_NAME=eval_${MODEL_NAME}


echo "[$(date '+%Y-%m-%d %H:%M:%S')] [步骤 4/4] 启动评测作业..."
EVAL_SRUN_OUTPUT=$(srun -p ${PARTITION} --job-name=${EVAL_JOB_NAME} --quotatype=${QUOTA_TYPE} \
    --gres=gpu:1  --cpus-per-task=16  \
    --kill-on-bad-exit=1 --async -o ${EVAL_LOG_FILE} \
    apptainer exec --nv  --bind /share:/share,/mnt:/mnt \
    --env LMUData="/share/wulijun/liyu/LMUData/oda" \
    /mnt/dhwfile/raise/user/caimengzhang/env/vmleval.sif \
    python /mnt/dhwfile/raise/user/caimengzhang/code/vlm_eval/vlm_eval.py ${INFER_PATH} 2>&1)

echo "${EVAL_SRUN_OUTPUT}"
EVAL_JOB_ID=$(echo "${EVAL_SRUN_OUTPUT}" | grep -oP 'job \K[0-9]+' | head -1)

if [ -z "${EVAL_JOB_ID}" ]; then
    echo "错误: 提交评测作业失败或未获得作业ID，脚本终止。"
    exit 1
fi
echo "评测作业ID: ${EVAL_JOB_ID}"
echo "评测日志: ${EVAL_LOG_FILE}"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] 等待评测作业 ${EVAL_JOB_ID} 完成..."

while [ -n "$(squeue -u ${USER_NAME} -h -j ${EVAL_JOB_ID})" ]; do
    sleep 60
done

# Check if job completed successfully (only check first line, remove trailing + if present)
EVAL_STATUS=$(sacct -j ${EVAL_JOB_ID} --format=State --noheader | head -1 | tr -d ' +')
echo "[$(date '+%Y-%m-%d %H:%M:%S')] 评测作业最终状态: ${EVAL_STATUS}"

if [[ "${EVAL_STATUS}" != "COMPLETED" ]]; then
    echo "错误: 评测作业执行失败, 状态: ${EVAL_STATUS}"
    exit 1
fi

echo "[$(date '+%Y-%m-%d %H:%M:%S')] 评测作业 ${EVAL_JOB_ID} 已成功完成"
echo ""
echo "[$(date '+%Y-%m-%d %H:%M:%S')] 正在提取准确率结果..."
srun -p ${PARTITION} --job-name=merge_${MODEL_NAME} --quotatype=${QUOTA_TYPE} --gres=gpu:0 \
    --kill-on-bad-exit=1 \
    apptainer exec --nv --cleanenv --bind /share:/share,/mnt:/mnt /mnt/dhwfile/raise/user/caimengzhang/env/vmleval.sif \
    python /mnt/dhwfile/raise/user/caimengzhang/code/vlm_eval/merge.py ${INFER_PATH} --model_prefix ${MODEL_NAME}

srun -p ${PARTITION} --job-name=convert_job --quotatype=${QUOTA_TYPE} \
    apptainer exec --nv --cleanenv --bind /share:/share,/mnt:/mnt /mnt/dhwfile/raise/user/caimengzhang/env/vmleval.sif \
    python /opt/VLMEvalKit/convert_to_json.py ${EVAL_PATH}/${MODEL_NAME}

rm -rf batchscript*

echo ""
echo "========================================"
echo "  流水线全部步骤已成功完成"
echo "  模型名称: ${MODEL_NAME}"
echo "  VLLM作业ID: ${VLLM_JOB_ID}"
echo "  推理作业ID: ${INFER_JOB_ID}"
echo "  评测作业ID: ${EVAL_JOB_ID}"
echo "  启动时间: ${START_TIME_DISPLAY}"
END_TIME=$(date +%s)
END_TIME_DISPLAY=$(date '+%Y-%m-%d %H:%M:%S')
DURATION=$((END_TIME - START_TIME))
HOURS=$((DURATION / 3600))
MINUTES=$(((DURATION % 3600) / 60))
SECONDS=$((DURATION % 60))
echo "  结束时间: ${END_TIME_DISPLAY}"
echo "  总耗时: ${HOURS}小时 ${MINUTES}分${SECONDS}秒"
echo "========================================"
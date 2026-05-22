#!/bin/bash
API_NPROC=64
USER_NAME=zhuyun
export OMP_NUM_THREADS=2
PARTITION=raise
QUOTA_TYPE=reserved
GPUS_PER_NODE=4
MODEL_NAME="$1"
MODEL_BASENAME=$(basename $MODEL_NAME)

mkdir -p verify_logs_mathv
srun -p ${PARTITION} --quotatype=${QUOTA_TYPE} --gres=gpu:${GPUS_PER_NODE} -x SH-IDCA1404-10-140-54-67,SH-IDCA1404-10-140-54-3 \
    python verify_mathv.py --model_name $MODEL_NAME --tensor_parallel_size ${GPUS_PER_NODE} 2>&1 | tee verify_logs_mathv/${MODEL_BASENAME}.log
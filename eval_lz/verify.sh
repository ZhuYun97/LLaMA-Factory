#!/bin/bash
API_NPROC=64
USER_NAME=zhuyun
export OMP_NUM_THREADS=2
PARTITION=belt_road
QUOTA_TYPE=reserved
GPUS_PER_NODE=4

MODEL_PATH="$1"
MODEL_BASENAME=$(basename $MODEL_PATH)

mkdir -p verify_logs
srun -p ${PARTITION} --quotatype=${QUOTA_TYPE} --gres=gpu:${GPUS_PER_NODE} -x SH-IDCA1404-10-140-54-67,SH-IDCA1404-10-140-54-3 \
    python verify_new.py --model_name $MODEL_PATH --tensor_parallel_size ${GPUS_PER_NODE} 2>&1 | tee verify_logs/${MODEL_BASENAME}.log
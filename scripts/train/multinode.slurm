#!/bin/bash
#SBATCH --job-name=fr_v2_packing_matched
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --time=48:00:00
#SBATCH --partition=raise
#SBATCH --output=logs/job_%j.out
#SBATCH --error=logs/job_%j.err

# Create logs directory
mkdir -p logs

# Set environment variables
export MASTER_ADDR=$(scontrol show hostname $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=29580
export GPUS_PER_NODE=8
export NNODES=$SLURM_JOB_NUM_NODES

# NCCL configuration
export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=0
export NCCL_SOCKET_IFNAME=bond0

# Python/PyTorch settings to prevent multiprocessing issues
# export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

# Increase limits
ulimit -n 10000000
ulimit -u 4096


echo "Starting training on $NNODES nodes, $GPUS_PER_NODE GPUs per node"
echo "Master: $MASTER_ADDR:$MASTER_PORT"
echo "CPUs per task: $SLURM_CPUS_PER_TASK"
echo "Temp dir: $TMPDIR"

# Launch training
srun --export=ALL bash -c '
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

FORCE_TORCHRUN=1 \
NNODES='"$NNODES"' \
NODE_RANK=$SLURM_NODEID \
NPROC_PER_NODE='"$GPUS_PER_NODE"' \
MASTER_ADDR='"$MASTER_ADDR"' \
MASTER_PORT='"$MASTER_PORT"' \
llamafactory-cli train /mnt/dhwfile/raise/user/zhuyun/LLaMA-Factory/examples/train_full/fr_v2_packing_matched_multinode.yaml
'

EXIT_CODE=$?
echo "Training completed with exit code: $EXIT_CODE"
exit $EXIT_CODE
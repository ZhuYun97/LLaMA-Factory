#!/bin/bash

#================================================================
# 1. 核心参数配置
#================================================================

export NUM_NODES=2
export GPUS_PER_NODE=8
export CONFIG_FILE="examples/train_full/fv_distilled_packing.yaml"
export PARTITION="belt_road"
export EXCLUDE_NODES="SH-IDC1-10-140-37-[48]"
export LOG_FILE="log/job-%j.log" # %j = Slurm Job ID

#================================================================
# 2. 环境变量 (OMP & NCCL)
#================================================================

export OMP_NUM_THREADS=1

# --- NCCL / GLOO 设置 (关键) ---
export NCCL_IB_DISABLE=0
export NCCL_IB_GID_INDEX=3
export NCCL_IB_HCA=mlx5_2,mlx5_3 #mlx5_0 # p1
export NCCL_SOCKET_IFNAME=bond0

# !! 新增: 
#    TCPStore (用于 torchrun rendezvous) 有时不遵循 NCCL_ 变量
#    明确设置 GLOO_ 变量可以强制它使用 bond0 接口
export GLOO_SOCKET_IFNAME=bond0

# 调试
# export NCCL_DEBUG=INFO
# export TORCH_DISTRIBUTED_DEBUG=INFO

#================================================================
# 3. 设置主节点端口 (动态获取)
#================================================================

# 必须 export, srun --export=ALL 会把它传递到所有节点
export MASTER_PORT=$(shuf -i 10000-65000 -n 1)

#================================================================
# 4. 构造并执行 srun 命令 (已修正)
#================================================================

# 导出这些变量, srun --export=ALL 会将它们传递到所有节点
export NNODES=$NUM_NODES
export NPROC_PER_NODE=$GPUS_PER_NODE
# CONFIG_FILE, MASTER_PORT, NCCL_*, GLOO_* 均已导出

# 如果 EXCLUDE_NODES 为空，则移除 --exclude 参数
EXCLUDE_CMD=""
if [[ -n "$EXCLUDE_NODES" ]]; then
    EXCLUDE_CMD="--exclude=$EXCLUDE_NODES"
fi

# 打印信息 (在提交节点上打印)
echo "========================================================="
echo "Submitting Slurm Job..."
echo "PARTITION: $PARTITION"
echo "TOTAL NODES: $NNODES"
echo "GPUS PER NODE: $NPROC_PER_NODE"
echo "LOG FILE: log/job-%j.log"
echo "MASTER_PORT (chosen): $MASTER_PORT"
echo "========================================================="

# !! 修正点:
#    不再使用 "bash -c '...'"
#    而是直接调用我们创建的 'start_worker.sh' 脚本
#    srun 将在所有 $NUM_NODES 个节点上启动 ./start_worker.sh
#    --export=ALL 确保 start_worker.sh 能看到所有已导出的变量

srun -p $PARTITION \
     --nodes=$NUM_NODES \
     --ntasks-per-node=1 \
     --gres=gpu:$GPUS_PER_NODE \
     $EXCLUDE_CMD \
     --quotatype=auto \
     --async \
     -o $LOG_FILE \
     --job-name=llama-factory \
     --export=ALL \
     /mnt/dhwfile/raise/user/zhuyun/LLaMA-Factory/scripts/train/start_worker.sh # <-- 关键更改

echo "Job $SLURM_JOB_ID submitted. Log will be in $LOG_FILE"
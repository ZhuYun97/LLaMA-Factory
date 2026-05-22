#!/bin/bash
#
# !! 这是在每个计算节点上运行的脚本 !!
# 它将通过 "srun --export=ALL ..." 继承所有环境变量
# (如: NNODES, NPROC_PER_NODE, MASTER_PORT, CONFIG_FILE, NCCL_*, GLOO_*)
#

# 1. 获取 Slurm 动态分配的变量
#    MASTER_ADDR 对所有节点都必须相同 (即 Rank 0 的主机名)
export MASTER_ADDR=$(scontrol show hostname $SLURM_NODELIST | head -n1)

#    NODE_RANK 对每个节点都不同 (0, 1, 2...)
export NODE_RANK=$SLURM_NODEID

# 2. 仅在 Rank 0 节点上打印一次调试信息，避免日志混乱
if [ "$NODE_RANK" -eq 0 ]; then
    echo "========================================================="
    echo "--- Rank 0 ($HOSTNAME) Starting Job ---"
    echo "SLURM JOB ID: $SLURM_JOB_ID"
    echo "NODE LIST: $SLURM_NODELIST"
    echo "TOTAL NODES: $NNODES"
    echo "GPUS PER NODE: $NPROC_PER_NODE"
    echo "---------------------------------------------------------"
    echo "MASTER_ADDR: $MASTER_ADDR"
    echo "MASTER_PORT: $MASTER_PORT"
    echo "NODE_RANK (this node): $NODE_RANK"
    echo "---------------------------------------------------------"
    echo "CONFIG_FILE: $CONFIG_FILE"
    echo "NCCL_IB_HCA: $NCCL_IB_HCA"
    echo "NCCL_SOCKET_IFNAME: $NCCL_SOCKET_IFNAME"
    echo "GLOO_SOCKET_IFNAME: $GLOO_SOCKET_IFNAME"
    echo "========================================================="
fi

# 3. 执行真正的训练命令
#    llamafactory-cli 会自动读取所有相关的环境变量
llamafactory-cli train $CONFIG_FILE
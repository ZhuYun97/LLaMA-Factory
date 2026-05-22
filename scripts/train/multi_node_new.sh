#!/bin/bash
set -euo pipefail  # Exit on error, undefined vars, pipe failures
set -x             # Debug output

###############################################################################
# Environment Setup
###############################################################################

# Shared cache for all nodes
export HF_DATASETS_CACHE="/mnt/dhwfile/raise/user/zhuyun/shared_cache/datasets"
export HF_HOME="/mnt/dhwfile/raise/user/zhuyun/shared_cache/huggingface"
export TRANSFORMERS_CACHE="/mnt/dhwfile/raise/user/zhuyun/shared_cache/transformers"

# NCCL Configuration
export NCCL_SOCKET_IFNAME=bond0
export NCCL_IB_DISABLE=0
export NCCL_DEBUG=INFO
export NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=3600
export TORCH_NCCL_BLOCKING_WAIT=1

# Force IPv4 to avoid IPv6 warnings
export NCCL_SOCKET_FAMILY=AF_INET
export GLOO_SOCKET_IFNAME=bond0

# Explicitly set rendezvous endpoint
export TORCHELASTIC_RDZV_ENDPOINT="${MASTER_ADDR}:${MASTER_PORT}"

# Performance tuning
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export HF_DATASETS_DISABLE_MP=1

# Debugging
export PYTHONFAULTHANDLER=1
export CUDA_LAUNCH_BLOCKING=0

###############################################################################
# SLURM Variables
###############################################################################

NNODES=${SLURM_JOB_NUM_NODES:-1}
NODE_RANK=${SLURM_NODEID:-0}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
MASTER_PORT=${MASTER_PORT:-29500}

# Get master address and resolve to IP
MASTER_HOSTNAME=$(scontrol show hostname $SLURM_NODELIST | head -n1)

# Try multiple methods to resolve hostname to IP
MASTER_ADDR=""

# Method 1: getent hosts
if [ -z "$MASTER_ADDR" ]; then
    MASTER_ADDR=$(getent hosts $MASTER_HOSTNAME 2>/dev/null | awk '{ print $1 }' | grep -E '^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+

echo "========================================"
echo "SLURM Job Configuration:"
echo "  Job ID: ${SLURM_JOB_ID:-unknown}"
echo "  Nodes: $NNODES"
echo "  Node Rank: $NODE_RANK"
echo "  GPUs per Node: $GPUS_PER_NODE"
echo "  Master: $MASTER_HOSTNAME ($MASTER_ADDR:$MASTER_PORT)"
echo "  Node List: ${SLURM_NODELIST:-unknown}"
echo "========================================"

###############################################################################
# Network Connectivity Check
###############################################################################

# Verify we have a valid IP address
if ! echo "$MASTER_ADDR" | grep -qE '^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+

###############################################################################
# Dataset Preprocessing (Rank 0 Only)
###############################################################################

CONFIG_PATH="/mnt/dhwfile/raise/user/zhuyun/LLaMA-Factory/examples/train_full/fr_v2_packing_matched.yaml"
PREPROCESS_DONE_FLAG="/mnt/dhwfile/raise/user/zhuyun/shared_cache/.preprocess_done_${SLURM_JOB_ID}"

if [ "$NODE_RANK" -eq 0 ]; then
    echo "========================================"
    echo "Rank 0: Starting dataset preprocessing..."
    echo "========================================"
    
    # Create temp directory
    mkdir -p ./tmp
    
    # Create preprocessing config
    cat > ./tmp/preprocess_only_${SLURM_JOB_ID}.yaml <<EOF
$(cat $CONFIG_PATH)
max_steps: 1
save_strategy: "no"
EOF
    
    # Run preprocessing
    if FORCE_TORCHRUN=0 llamafactory-cli train ./tmp/preprocess_only_${SLURM_JOB_ID}.yaml; then
        echo "Rank 0: Dataset preprocessing completed successfully!"
        touch $PREPROCESS_DONE_FLAG
    else
        echo "ERROR: Dataset preprocessing failed!"
        exit 1
    fi
    
    # Cleanup temp config
    rm -f ./tmp/preprocess_only_${SLURM_JOB_ID}.yaml
else
    echo "========================================"
    echo "Rank $NODE_RANK: Waiting for preprocessing..."
    echo "========================================"
    
    # Wait for rank 0 to finish preprocessing (max 30 minutes)
    WAIT_SECONDS=0
    MAX_WAIT=1800
    
    while [ ! -f "$PREPROCESS_DONE_FLAG" ] && [ $WAIT_SECONDS -lt $MAX_WAIT ]; do
        sleep 10
        WAIT_SECONDS=$((WAIT_SECONDS + 10))
        if [ $((WAIT_SECONDS % 60)) -eq 0 ]; then
            echo "Waiting for preprocessing... ${WAIT_SECONDS}s elapsed"
        fi
    done
    
    if [ ! -f "$PREPROCESS_DONE_FLAG" ]; then
        echo "ERROR: Preprocessing timeout after ${MAX_WAIT}s"
        exit 1
    fi
    
    echo "Rank $NODE_RANK: Preprocessing complete, proceeding to training"
fi

###############################################################################
# Synchronization Barrier
###############################################################################

# Additional sleep to ensure all nodes are ready
# Stagger by rank to avoid thundering herd
sleep $((NODE_RANK * 2 + 5))

echo "========================================"
echo "Node $NODE_RANK ready, starting distributed training..."
echo "========================================"

###############################################################################
# Launch Distributed Training
###############################################################################

FORCE_TORCHRUN=1 \
NNODES=$NNODES \
NODE_RANK=$NODE_RANK \
NPROC_PER_NODE=$GPUS_PER_NODE \
MASTER_ADDR=$MASTER_ADDR \
MASTER_PORT=$MASTER_PORT \
llamafactory-cli train $CONFIG_PATH

# Capture exit code
EXIT_CODE=$?

###############################################################################
# Cleanup (Rank 0 Only)
###############################################################################

if [ "$NODE_RANK" -eq 0 ]; then
    rm -f $PREPROCESS_DONE_FLAG
fi

if [ $EXIT_CODE -eq 0 ]; then
    echo "========================================"
    echo "Training completed successfully!"
    echo "========================================"
else
    echo "========================================"
    echo "Training failed with exit code: $EXIT_CODE"
    echo "========================================"
fi

exit $EXIT_CODE | head -n1)
fi

# Method 2: scontrol show node
if [ -z "$MASTER_ADDR" ]; then
    MASTER_ADDR=$(scontrol show node $MASTER_HOSTNAME | grep -oP 'NodeAddr=\K[^ ]+' | head -n1)
fi

# Method 3: ping to extract IP
if [ -z "$MASTER_ADDR" ]; then
    MASTER_ADDR=$(ping -c 1 -W 2 $MASTER_HOSTNAME 2>/dev/null | grep -oP '^\d+\.\d+\.\d+\.\d+' | head -n1)
fi

# Method 4: Extract from hostname pattern (SH-IDCA1404-10-140-54-4 -> 10.140.54.4)
if [ -z "$MASTER_ADDR" ]; then
    MASTER_ADDR=$(echo $MASTER_HOSTNAME | grep -oP '\d+-\d+-\d+-\d+

echo "========================================"
echo "SLURM Job Configuration:"
echo "  Job ID: ${SLURM_JOB_ID:-unknown}"
echo "  Nodes: $NNODES"
echo "  Node Rank: $NODE_RANK"
echo "  GPUs per Node: $GPUS_PER_NODE"
echo "  Master: $MASTER_HOSTNAME ($MASTER_ADDR:$MASTER_PORT)"
echo "  Node List: ${SLURM_NODELIST:-unknown}"
echo "========================================"

###############################################################################
# Network Connectivity Check
###############################################################################

if [ "$NODE_RANK" -ne 0 ]; then
    echo "Testing connectivity to master node..."
    if ! ping -c 3 -W 5 $MASTER_ADDR; then
        echo "ERROR: Cannot ping master node $MASTER_ADDR"
        exit 1
    fi
    echo "Connectivity check passed!"
fi

###############################################################################
# Dataset Preprocessing (Rank 0 Only)
###############################################################################

CONFIG_PATH="/mnt/dhwfile/raise/user/zhuyun/LLaMA-Factory/examples/train_full/fr_v2_packing_matched.yaml"
PREPROCESS_DONE_FLAG="/mnt/dhwfile/raise/user/zhuyun/shared_cache/.preprocess_done_${SLURM_JOB_ID}"

if [ "$NODE_RANK" -eq 0 ]; then
    echo "========================================"
    echo "Rank 0: Starting dataset preprocessing..."
    echo "========================================"
    
    # Create temp directory
    mkdir -p ./tmp
    
    # Create preprocessing config
    cat > ./tmp/preprocess_only_${SLURM_JOB_ID}.yaml <<EOF
$(cat $CONFIG_PATH)
max_steps: 1
save_strategy: "no"
EOF
    
    # Run preprocessing
    if FORCE_TORCHRUN=0 llamafactory-cli train ./tmp/preprocess_only_${SLURM_JOB_ID}.yaml; then
        echo "Rank 0: Dataset preprocessing completed successfully!"
        touch $PREPROCESS_DONE_FLAG
    else
        echo "ERROR: Dataset preprocessing failed!"
        exit 1
    fi
    
    # Cleanup temp config
    rm -f ./tmp/preprocess_only_${SLURM_JOB_ID}.yaml
else
    echo "========================================"
    echo "Rank $NODE_RANK: Waiting for preprocessing..."
    echo "========================================"
    
    # Wait for rank 0 to finish preprocessing (max 30 minutes)
    WAIT_SECONDS=0
    MAX_WAIT=1800
    
    while [ ! -f "$PREPROCESS_DONE_FLAG" ] && [ $WAIT_SECONDS -lt $MAX_WAIT ]; do
        sleep 10
        WAIT_SECONDS=$((WAIT_SECONDS + 10))
        if [ $((WAIT_SECONDS % 60)) -eq 0 ]; then
            echo "Waiting for preprocessing... ${WAIT_SECONDS}s elapsed"
        fi
    done
    
    if [ ! -f "$PREPROCESS_DONE_FLAG" ]; then
        echo "ERROR: Preprocessing timeout after ${MAX_WAIT}s"
        exit 1
    fi
    
    echo "Rank $NODE_RANK: Preprocessing complete, proceeding to training"
fi

###############################################################################
# Synchronization Barrier
###############################################################################

# Additional sleep to ensure all nodes are ready
# Stagger by rank to avoid thundering herd
sleep $((NODE_RANK * 2 + 5))

echo "========================================"
echo "Node $NODE_RANK ready, starting distributed training..."
echo "========================================"

###############################################################################
# Launch Distributed Training
###############################################################################

FORCE_TORCHRUN=1 \
NNODES=$NNODES \
NODE_RANK=$NODE_RANK \
NPROC_PER_NODE=$GPUS_PER_NODE \
MASTER_ADDR=$MASTER_ADDR \
MASTER_PORT=$MASTER_PORT \
llamafactory-cli train $CONFIG_PATH

# Capture exit code
EXIT_CODE=$?

###############################################################################
# Cleanup (Rank 0 Only)
###############################################################################

if [ "$NODE_RANK" -eq 0 ]; then
    rm -f $PREPROCESS_DONE_FLAG
fi

if [ $EXIT_CODE -eq 0 ]; then
    echo "========================================"
    echo "Training completed successfully!"
    echo "========================================"
else
    echo "========================================"
    echo "Training failed with exit code: $EXIT_CODE"
    echo "========================================"
fi

exit $EXIT_CODE | tr '-' '.')
fi

# Fallback to hostname if all methods fail
if [ -z "$MASTER_ADDR" ]; then
    echo "ERROR: Could not resolve $MASTER_HOSTNAME to IP address"
    echo "Falling back to hostname (may cause connection issues)"
    MASTER_ADDR=$MASTER_HOSTNAME
else
    echo "Successfully resolved $MASTER_HOSTNAME to $MASTER_ADDR"
fi

echo "========================================"
echo "SLURM Job Configuration:"
echo "  Job ID: ${SLURM_JOB_ID:-unknown}"
echo "  Nodes: $NNODES"
echo "  Node Rank: $NODE_RANK"
echo "  GPUs per Node: $GPUS_PER_NODE"
echo "  Master: $MASTER_HOSTNAME ($MASTER_ADDR:$MASTER_PORT)"
echo "  Node List: ${SLURM_NODELIST:-unknown}"
echo "========================================"

###############################################################################
# Network Connectivity Check
###############################################################################

if [ "$NODE_RANK" -ne 0 ]; then
    echo "Testing connectivity to master node..."
    if ! ping -c 3 -W 5 $MASTER_ADDR; then
        echo "ERROR: Cannot ping master node $MASTER_ADDR"
        exit 1
    fi
    echo "Connectivity check passed!"
fi

###############################################################################
# Dataset Preprocessing (Rank 0 Only)
###############################################################################

CONFIG_PATH="/mnt/dhwfile/raise/user/zhuyun/LLaMA-Factory/examples/train_full/fr_v2_packing_matched.yaml"
PREPROCESS_DONE_FLAG="/mnt/dhwfile/raise/user/zhuyun/shared_cache/.preprocess_done_${SLURM_JOB_ID}"

if [ "$NODE_RANK" -eq 0 ]; then
    echo "========================================"
    echo "Rank 0: Starting dataset preprocessing..."
    echo "========================================"
    
    # Create temp directory
    mkdir -p ./tmp
    
    # Create preprocessing config
    cat > ./tmp/preprocess_only_${SLURM_JOB_ID}.yaml <<EOF
$(cat $CONFIG_PATH)
max_steps: 1
save_strategy: "no"
EOF
    
    # Run preprocessing
    if FORCE_TORCHRUN=0 llamafactory-cli train ./tmp/preprocess_only_${SLURM_JOB_ID}.yaml; then
        echo "Rank 0: Dataset preprocessing completed successfully!"
        touch $PREPROCESS_DONE_FLAG
    else
        echo "ERROR: Dataset preprocessing failed!"
        exit 1
    fi
    
    # Cleanup temp config
    rm -f ./tmp/preprocess_only_${SLURM_JOB_ID}.yaml
else
    echo "========================================"
    echo "Rank $NODE_RANK: Waiting for preprocessing..."
    echo "========================================"
    
    # Wait for rank 0 to finish preprocessing (max 30 minutes)
    WAIT_SECONDS=0
    MAX_WAIT=1800
    
    while [ ! -f "$PREPROCESS_DONE_FLAG" ] && [ $WAIT_SECONDS -lt $MAX_WAIT ]; do
        sleep 10
        WAIT_SECONDS=$((WAIT_SECONDS + 10))
        if [ $((WAIT_SECONDS % 60)) -eq 0 ]; then
            echo "Waiting for preprocessing... ${WAIT_SECONDS}s elapsed"
        fi
    done
    
    if [ ! -f "$PREPROCESS_DONE_FLAG" ]; then
        echo "ERROR: Preprocessing timeout after ${MAX_WAIT}s"
        exit 1
    fi
    
    echo "Rank $NODE_RANK: Preprocessing complete, proceeding to training"
fi

###############################################################################
# Synchronization Barrier
###############################################################################

# Additional sleep to ensure all nodes are ready
# Stagger by rank to avoid thundering herd
sleep $((NODE_RANK * 2 + 5))

echo "========================================"
echo "Node $NODE_RANK ready, starting distributed training..."
echo "========================================"

###############################################################################
# Launch Distributed Training
###############################################################################

FORCE_TORCHRUN=1 \
NNODES=$NNODES \
NODE_RANK=$NODE_RANK \
NPROC_PER_NODE=$GPUS_PER_NODE \
MASTER_ADDR=$MASTER_ADDR \
MASTER_PORT=$MASTER_PORT \
llamafactory-cli train $CONFIG_PATH

# Capture exit code
EXIT_CODE=$?

###############################################################################
# Cleanup (Rank 0 Only)
###############################################################################

if [ "$NODE_RANK" -eq 0 ]; then
    rm -f $PREPROCESS_DONE_FLAG
fi

if [ $EXIT_CODE -eq 0 ]; then
    echo "========================================"
    echo "Training completed successfully!"
    echo "========================================"
else
    echo "========================================"
    echo "Training failed with exit code: $EXIT_CODE"
    echo "========================================"
fi

exit $EXIT_CODE; then
    echo "ERROR: MASTER_ADDR=$MASTER_ADDR is not a valid IPv4 address!"
    exit 1
fi

if [ "$NODE_RANK" -ne 0 ]; then
    echo "Testing connectivity to master node at $MASTER_ADDR..."
    
    # Test ping
    if ! ping -c 3 -W 5 $MASTER_ADDR; then
        echo "ERROR: Cannot ping master node $MASTER_ADDR"
        exit 1
    fi
    
    # Test if we can connect to the port (use timeout)
    echo "Testing TCP connectivity to $MASTER_ADDR:$MASTER_PORT..."
    if ! timeout 5 bash -c "echo > /dev/tcp/$MASTER_ADDR/$MASTER_PORT" 2>/dev/null; then
        echo "WARNING: Cannot connect to $MASTER_ADDR:$MASTER_PORT yet (master may not be listening)"
        echo "Will retry during torchrun initialization..."
    else
        echo "TCP connectivity check passed!"
    fi
    
    echo "Connectivity check completed!"
fi

###############################################################################
# Dataset Preprocessing (Rank 0 Only)
###############################################################################

CONFIG_PATH="/mnt/dhwfile/raise/user/zhuyun/LLaMA-Factory/examples/train_full/fr_v2_packing_matched.yaml"
PREPROCESS_DONE_FLAG="/mnt/dhwfile/raise/user/zhuyun/shared_cache/.preprocess_done_${SLURM_JOB_ID}"

if [ "$NODE_RANK" -eq 0 ]; then
    echo "========================================"
    echo "Rank 0: Starting dataset preprocessing..."
    echo "========================================"
    
    # Create temp directory
    mkdir -p ./tmp
    
    # Create preprocessing config
    cat > ./tmp/preprocess_only_${SLURM_JOB_ID}.yaml <<EOF
$(cat $CONFIG_PATH)
max_steps: 1
save_strategy: "no"
EOF
    
    # Run preprocessing
    if FORCE_TORCHRUN=0 llamafactory-cli train ./tmp/preprocess_only_${SLURM_JOB_ID}.yaml; then
        echo "Rank 0: Dataset preprocessing completed successfully!"
        touch $PREPROCESS_DONE_FLAG
    else
        echo "ERROR: Dataset preprocessing failed!"
        exit 1
    fi
    
    # Cleanup temp config
    rm -f ./tmp/preprocess_only_${SLURM_JOB_ID}.yaml
else
    echo "========================================"
    echo "Rank $NODE_RANK: Waiting for preprocessing..."
    echo "========================================"
    
    # Wait for rank 0 to finish preprocessing (max 30 minutes)
    WAIT_SECONDS=0
    MAX_WAIT=1800
    
    while [ ! -f "$PREPROCESS_DONE_FLAG" ] && [ $WAIT_SECONDS -lt $MAX_WAIT ]; do
        sleep 10
        WAIT_SECONDS=$((WAIT_SECONDS + 10))
        if [ $((WAIT_SECONDS % 60)) -eq 0 ]; then
            echo "Waiting for preprocessing... ${WAIT_SECONDS}s elapsed"
        fi
    done
    
    if [ ! -f "$PREPROCESS_DONE_FLAG" ]; then
        echo "ERROR: Preprocessing timeout after ${MAX_WAIT}s"
        exit 1
    fi
    
    echo "Rank $NODE_RANK: Preprocessing complete, proceeding to training"
fi

###############################################################################
# Synchronization Barrier
###############################################################################

# Additional sleep to ensure all nodes are ready
# Stagger by rank to avoid thundering herd
sleep $((NODE_RANK * 2 + 5))

echo "========================================"
echo "Node $NODE_RANK ready, starting distributed training..."
echo "========================================"

###############################################################################
# Launch Distributed Training
###############################################################################

FORCE_TORCHRUN=1 \
NNODES=$NNODES \
NODE_RANK=$NODE_RANK \
NPROC_PER_NODE=$GPUS_PER_NODE \
MASTER_ADDR=$MASTER_ADDR \
MASTER_PORT=$MASTER_PORT \
llamafactory-cli train $CONFIG_PATH

# Capture exit code
EXIT_CODE=$?

###############################################################################
# Cleanup (Rank 0 Only)
###############################################################################

if [ "$NODE_RANK" -eq 0 ]; then
    rm -f $PREPROCESS_DONE_FLAG
fi

if [ $EXIT_CODE -eq 0 ]; then
    echo "========================================"
    echo "Training completed successfully!"
    echo "========================================"
else
    echo "========================================"
    echo "Training failed with exit code: $EXIT_CODE"
    echo "========================================"
fi

exit $EXIT_CODE | head -n1)
fi

# Method 2: scontrol show node
if [ -z "$MASTER_ADDR" ]; then
    MASTER_ADDR=$(scontrol show node $MASTER_HOSTNAME | grep -oP 'NodeAddr=\K[^ ]+' | head -n1)
fi

# Method 3: ping to extract IP
if [ -z "$MASTER_ADDR" ]; then
    MASTER_ADDR=$(ping -c 1 -W 2 $MASTER_HOSTNAME 2>/dev/null | grep -oP '^\d+\.\d+\.\d+\.\d+' | head -n1)
fi

# Method 4: Extract from hostname pattern (SH-IDCA1404-10-140-54-4 -> 10.140.54.4)
if [ -z "$MASTER_ADDR" ]; then
    MASTER_ADDR=$(echo $MASTER_HOSTNAME | grep -oP '\d+-\d+-\d+-\d+

echo "========================================"
echo "SLURM Job Configuration:"
echo "  Job ID: ${SLURM_JOB_ID:-unknown}"
echo "  Nodes: $NNODES"
echo "  Node Rank: $NODE_RANK"
echo "  GPUs per Node: $GPUS_PER_NODE"
echo "  Master: $MASTER_HOSTNAME ($MASTER_ADDR:$MASTER_PORT)"
echo "  Node List: ${SLURM_NODELIST:-unknown}"
echo "========================================"

###############################################################################
# Network Connectivity Check
###############################################################################

if [ "$NODE_RANK" -ne 0 ]; then
    echo "Testing connectivity to master node..."
    if ! ping -c 3 -W 5 $MASTER_ADDR; then
        echo "ERROR: Cannot ping master node $MASTER_ADDR"
        exit 1
    fi
    echo "Connectivity check passed!"
fi

###############################################################################
# Dataset Preprocessing (Rank 0 Only)
###############################################################################

CONFIG_PATH="/mnt/dhwfile/raise/user/zhuyun/LLaMA-Factory/examples/train_full/fr_v2_packing_matched.yaml"
PREPROCESS_DONE_FLAG="/mnt/dhwfile/raise/user/zhuyun/shared_cache/.preprocess_done_${SLURM_JOB_ID}"

if [ "$NODE_RANK" -eq 0 ]; then
    echo "========================================"
    echo "Rank 0: Starting dataset preprocessing..."
    echo "========================================"
    
    # Create temp directory
    mkdir -p ./tmp
    
    # Create preprocessing config
    cat > ./tmp/preprocess_only_${SLURM_JOB_ID}.yaml <<EOF
$(cat $CONFIG_PATH)
max_steps: 1
save_strategy: "no"
EOF
    
    # Run preprocessing
    if FORCE_TORCHRUN=0 llamafactory-cli train ./tmp/preprocess_only_${SLURM_JOB_ID}.yaml; then
        echo "Rank 0: Dataset preprocessing completed successfully!"
        touch $PREPROCESS_DONE_FLAG
    else
        echo "ERROR: Dataset preprocessing failed!"
        exit 1
    fi
    
    # Cleanup temp config
    rm -f ./tmp/preprocess_only_${SLURM_JOB_ID}.yaml
else
    echo "========================================"
    echo "Rank $NODE_RANK: Waiting for preprocessing..."
    echo "========================================"
    
    # Wait for rank 0 to finish preprocessing (max 30 minutes)
    WAIT_SECONDS=0
    MAX_WAIT=1800
    
    while [ ! -f "$PREPROCESS_DONE_FLAG" ] && [ $WAIT_SECONDS -lt $MAX_WAIT ]; do
        sleep 10
        WAIT_SECONDS=$((WAIT_SECONDS + 10))
        if [ $((WAIT_SECONDS % 60)) -eq 0 ]; then
            echo "Waiting for preprocessing... ${WAIT_SECONDS}s elapsed"
        fi
    done
    
    if [ ! -f "$PREPROCESS_DONE_FLAG" ]; then
        echo "ERROR: Preprocessing timeout after ${MAX_WAIT}s"
        exit 1
    fi
    
    echo "Rank $NODE_RANK: Preprocessing complete, proceeding to training"
fi

###############################################################################
# Synchronization Barrier
###############################################################################

# Additional sleep to ensure all nodes are ready
# Stagger by rank to avoid thundering herd
sleep $((NODE_RANK * 2 + 5))

echo "========================================"
echo "Node $NODE_RANK ready, starting distributed training..."
echo "========================================"

###############################################################################
# Launch Distributed Training
###############################################################################

FORCE_TORCHRUN=1 \
NNODES=$NNODES \
NODE_RANK=$NODE_RANK \
NPROC_PER_NODE=$GPUS_PER_NODE \
MASTER_ADDR=$MASTER_ADDR \
MASTER_PORT=$MASTER_PORT \
llamafactory-cli train $CONFIG_PATH

# Capture exit code
EXIT_CODE=$?

###############################################################################
# Cleanup (Rank 0 Only)
###############################################################################

if [ "$NODE_RANK" -eq 0 ]; then
    rm -f $PREPROCESS_DONE_FLAG
fi

if [ $EXIT_CODE -eq 0 ]; then
    echo "========================================"
    echo "Training completed successfully!"
    echo "========================================"
else
    echo "========================================"
    echo "Training failed with exit code: $EXIT_CODE"
    echo "========================================"
fi

exit $EXIT_CODE | tr '-' '.')
fi

# Fallback to hostname if all methods fail
if [ -z "$MASTER_ADDR" ]; then
    echo "ERROR: Could not resolve $MASTER_HOSTNAME to IP address"
    echo "Falling back to hostname (may cause connection issues)"
    MASTER_ADDR=$MASTER_HOSTNAME
else
    echo "Successfully resolved $MASTER_HOSTNAME to $MASTER_ADDR"
fi

echo "========================================"
echo "SLURM Job Configuration:"
echo "  Job ID: ${SLURM_JOB_ID:-unknown}"
echo "  Nodes: $NNODES"
echo "  Node Rank: $NODE_RANK"
echo "  GPUs per Node: $GPUS_PER_NODE"
echo "  Master: $MASTER_HOSTNAME ($MASTER_ADDR:$MASTER_PORT)"
echo "  Node List: ${SLURM_NODELIST:-unknown}"
echo "========================================"

###############################################################################
# Network Connectivity Check
###############################################################################

if [ "$NODE_RANK" -ne 0 ]; then
    echo "Testing connectivity to master node..."
    if ! ping -c 3 -W 5 $MASTER_ADDR; then
        echo "ERROR: Cannot ping master node $MASTER_ADDR"
        exit 1
    fi
    echo "Connectivity check passed!"
fi

###############################################################################
# Dataset Preprocessing (Rank 0 Only)
###############################################################################

CONFIG_PATH="/mnt/dhwfile/raise/user/zhuyun/LLaMA-Factory/examples/train_full/fr_v2_packing_matched.yaml"
PREPROCESS_DONE_FLAG="/mnt/dhwfile/raise/user/zhuyun/shared_cache/.preprocess_done_${SLURM_JOB_ID}"

if [ "$NODE_RANK" -eq 0 ]; then
    echo "========================================"
    echo "Rank 0: Starting dataset preprocessing..."
    echo "========================================"
    
    # Create temp directory
    mkdir -p ./tmp
    
    # Create preprocessing config
    cat > ./tmp/preprocess_only_${SLURM_JOB_ID}.yaml <<EOF
$(cat $CONFIG_PATH)
max_steps: 1
save_strategy: "no"
EOF
    
    # Run preprocessing
    if FORCE_TORCHRUN=0 llamafactory-cli train ./tmp/preprocess_only_${SLURM_JOB_ID}.yaml; then
        echo "Rank 0: Dataset preprocessing completed successfully!"
        touch $PREPROCESS_DONE_FLAG
    else
        echo "ERROR: Dataset preprocessing failed!"
        exit 1
    fi
    
    # Cleanup temp config
    rm -f ./tmp/preprocess_only_${SLURM_JOB_ID}.yaml
else
    echo "========================================"
    echo "Rank $NODE_RANK: Waiting for preprocessing..."
    echo "========================================"
    
    # Wait for rank 0 to finish preprocessing (max 30 minutes)
    WAIT_SECONDS=0
    MAX_WAIT=1800
    
    while [ ! -f "$PREPROCESS_DONE_FLAG" ] && [ $WAIT_SECONDS -lt $MAX_WAIT ]; do
        sleep 10
        WAIT_SECONDS=$((WAIT_SECONDS + 10))
        if [ $((WAIT_SECONDS % 60)) -eq 0 ]; then
            echo "Waiting for preprocessing... ${WAIT_SECONDS}s elapsed"
        fi
    done
    
    if [ ! -f "$PREPROCESS_DONE_FLAG" ]; then
        echo "ERROR: Preprocessing timeout after ${MAX_WAIT}s"
        exit 1
    fi
    
    echo "Rank $NODE_RANK: Preprocessing complete, proceeding to training"
fi

###############################################################################
# Synchronization Barrier
###############################################################################

# Additional sleep to ensure all nodes are ready
# Stagger by rank to avoid thundering herd
sleep $((NODE_RANK * 2 + 5))

echo "========================================"
echo "Node $NODE_RANK ready, starting distributed training..."
echo "========================================"

###############################################################################
# Launch Distributed Training
###############################################################################

FORCE_TORCHRUN=1 \
NNODES=$NNODES \
NODE_RANK=$NODE_RANK \
NPROC_PER_NODE=$GPUS_PER_NODE \
MASTER_ADDR=$MASTER_ADDR \
MASTER_PORT=$MASTER_PORT \
llamafactory-cli train $CONFIG_PATH

# Capture exit code
EXIT_CODE=$?

###############################################################################
# Cleanup (Rank 0 Only)
###############################################################################

if [ "$NODE_RANK" -eq 0 ]; then
    rm -f $PREPROCESS_DONE_FLAG
fi

if [ $EXIT_CODE -eq 0 ]; then
    echo "========================================"
    echo "Training completed successfully!"
    echo "========================================"
else
    echo "========================================"
    echo "Training failed with exit code: $EXIT_CODE"
    echo "========================================"
fi

exit $EXIT_CODE
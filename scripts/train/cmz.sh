export OMP_NUM_THREADS=1 # 建议设为1，减少CPU线程竞争
export NCCL_IB_DISABLE=0
export NCCL_IB_GID_INDEX=3
# 将 eth0 替换为您的 InfiniBand 网卡名称，例如 ib0
#export NCCL_SOCKET_IFNAME=ib0 
# 如果是 InfiniBand，最好也指定这个变量
#export NCCL_IB_HCA=ib0
#export NCCL_IB_HCA=mlx5_2,mlx5_3 #p2
export NCCL_IB_HCA=mlx5_0 #p1
export NCCL_SOCKET_IFNAME=bond0
#export NCCL_IB_HCA=bond0

# 在遇到问题时，取消注释以获取详细日志
export NCCL_DEBUG=INFO 
export GPUS_PER_NODE=8
export NNODES=4
export MASTER_PORT=29753

#!/bin/bash

# source activate sft
# source activate llama-factory
# cd /mnt/petrelfs/linhonglin/cot-llamafactory/LLaMA-Factory-1.9
#cd /mnt/petrelfs/linhonglin/cot-llamafactory/LLaMA-Factory

START_TIME=`date +%Y%m%d-%H:%M`

N_EPOCH=3
model_names=(
    # "deepseek-ai/deepseek-math-7b-base"
    # "Qwen/Qwen2.5-Math-7B"
    "/mnt/dhwfile/raise/user/zhuyun/Qwen3-VL-8B-Instruct"
)
deepspeed_configs=(
    "examples/deepspeed/ds_z3_config.json"
)
data_paths=(
    # numinamath
    # matht50k
    # caco1_3m
    # caco1_3m_75
    # woverify
    # caco1.3M,cacov2_365k,dp
    # woverify_1m
    # woverify_100k
    # math_596k_alpaca
    #open-thoughts-1.2M
    # nvidia-OpenMathReasoning-cot   
    # OmniThought-0528
    #rStar-Coder-sft
    #FailRate-data-100k
    #OpenMathReasoning-cot
    #Open-Omega-Forge-1M
    #overall-v1-500k
    overall-v4c-500k
    #100k-fail-0608-40k-qwen3-30B-60k-am-correct-answers
    #100k-AM-infer-60k-correct-40k-unverified
)
template="default"
# template="math2"
# template="qwen"
# template="empty"
# template="qwenqft"
# template="math-qa"


FORCE_TORCHRUN=1 NNODES=$NNODES NODE_RANK=$SLURM_NODEID NPROC_PER_NODE=$GPUS_PER_NODE MASTER_ADDR=$(scontrol show hostname $SLURM_NODELIST | head -n1) MASTER_PORT=${MASTER_PORT} llamafactory-cli train \
    --deepspeed /mnt/dhwfile/raise/user/zhuyun/LLaMA-Factory/examples/deepspeed/ds_z3_fp8_config.json \
    --stage sft \
    --do_train True \
    --use_fast_tokenizer \
    --flash_attn fa2 \
    --model_name_or_path /mnt/dhwfile/raise/user/zhuyun/Qwen3-VL-8B-Instruct \
    --dataset mmr1_distilled_matched,VisualSphinx_distilled_matched,sqa_distilled_matched,tqa_distilled_matched,Euclid30K_distilled_matched,geo170k_distilled_matched,visualwebinstruct_distilled_matched,mmopenr1-8k_distilled_matched,geometry3k_distilled_matched,ai2d_merged_distilled_matched \
    --template qwen3_vl \
    --seed 42 \
    --finetuning_type full \
    --preprocessing_num_workers 4 \
    --output_dir saves/qwen3vl-8b/full/fr_v2_packing_matched_12288_1e-5_multinode \
    --warmup_ratio 0.1 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 2 \
    --ddp_timeout 280000000 \
    --learning_rate 1e-5 \
    --lr_scheduler_type cosine \
    --logging_steps 5 \
    --cutoff_len 12288 \
    --save_steps 10000000 \
    --save_total_limit  1 \
    --plot_loss True \
    --num_train_epochs 3 \
    --bf16 True \
    --save_only_model \
    --report_to none \
    --use_liger_kernel \
    --packing True
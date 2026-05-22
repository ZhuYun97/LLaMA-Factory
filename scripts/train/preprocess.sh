#!/bin/bash
# preprocess.sh - 在单节点上预处理数据

export HF_DATASETS_CACHE=/mnt/dhwfile/raise/user/zhuyun/.cache/huggingface/datasets
export PYTHONUNBUFFERED=1

# 使用单GPU预处理数据
srun -p raise --gres=gpu:1 python -c "
from llamafactory.data import get_dataset
from llamafactory.hparams import get_train_args

# 加载参数
model_args, data_args, training_args, finetuning_args, generating_args = get_train_args({
    'config_file': '/mnt/dhwfile/raise/user/zhuyun/LLaMA-Factory/examples/train_full/fr_v2_packing_matched.yaml'
})
print("model_args", model_args)
# 预处理数据
print('Starting data preprocessing...')
dataset = get_dataset(
    model_args=model_args,
    data_args=data_args,
    training_args=training_args,
    stage='sft'
)
print(f'Dataset preprocessed: {len(dataset)} samples')
print('Cache saved, ready for distributed training')
"
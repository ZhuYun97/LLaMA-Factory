srun -p belt_road --gres=gpu:8 llamafactory-cli train \
    --model_name_or_path /mnt/dhwfile/raise/user/zhuyun/Qwen3-VL-8B-Instruct \
    --dataset_dir /mnt/dhwfile/raise/dcvlr/datasets/scivqa \
    --dataset_format parquet \
    --image_column image \
    --instruction_column instruction \
    --input_column input \
    --output_column output \
    --stage sft \
    --output_dir ./saves/qwen2_5vl-7b/full/fv_distilled

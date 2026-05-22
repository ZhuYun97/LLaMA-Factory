srun -p belt_road \
     -N 2 \
     --ntasks-per-node=8 \
     --gres=gpu:8 \
     llamafactory-cli train /mnt/dhwfile/raise/user/zhuyun/LLaMA-Factory/examples/train_full/fv_distilled.yaml




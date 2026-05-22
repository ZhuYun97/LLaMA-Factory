# srun -p belt_road --gres=gpu:8 llamafactory-cli train examples/train_full/wemath.yaml
# srun -p belt_road --gres=gpu:8 llamafactory-cli train examples/train_full/geomverse.yaml
srun -p belt_road --gres=gpu:8 llamafactory-cli train examples/train_full/mmk12_distilled.yaml
srun -p belt_road --gres=gpu:8 llamafactory-cli train examples/train_full/virl_distilled.yaml
srun -p belt_road --gres=gpu:8 llamafactory-cli train examples/train_full/walton_distilled.yaml
srun -p belt_road --gres=gpu:8 llamafactory-cli train examples/train_full/wemathpro_distilled.yaml
srun -p belt_road --gres=gpu:8 llamafactory-cli train examples/train_full/wemathsft_distilled.yaml
srun -p belt_road --gres=gpu:8 llamafactory-cli train examples/train_full/wemathstandard_distilled.yaml

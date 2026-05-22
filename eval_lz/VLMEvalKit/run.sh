#! /bin/bash
source activate vlmeval
#BenchMark_Name="MathVista_MINI MathVision_MINI MathVerse_MINI Dynamath MMMU_DEV_VAL LogicVista VisuLogic SEEDBench2 MMBench_DEV_EN_V11 RealWorldQA MMStar ChartQA_TEST OCRBench InfoVQA_TEST CharXiv_descriptive_val CharXiv_reasoning_val"
BenchMark_Name="MMStar"
QUOTA_TYPE=reserved
paration=raise
NUM_GPUS=4
export LMUData="/share/wulijun/liyu/LMUData/oda"

jobname="original"

export VLLM_WORKER_MULTIPROC_METHOD=spawn

start_time=$(date +%s)
start_time_disp=$(date '+%Y-%m-%d %H:%M:%S')
echo "===== 开始运行: $start_time_disp ====="

srun  -N 1 -p ${paration} --job-name=${jobname} --quotatype=${QUOTA_TYPE} \
    --gres=gpu:${NUM_GPUS}  --cpus-per-task=16 --kill-on-bad-exit=1 \
    torchrun --nproc-per-node=${NUM_GPUS} run.py --data ${BenchMark_Name} --model Qwen2.5-VL-7B-Instruct --work-dir "./outputs_qwen7b_${jobname}" --verbose  --reuse

end_time=$(date +%s)
end_time_disp=$(date '+%Y-%m-%d %H:%M:%S')
duration=$((end_time - start_time))
echo "===== 结束运行: $end_time_disp ====="
echo "总共用时: $duration 秒"




DATA=$1
GPU=$2
EXP=$3
python -m tools.test --config config_files/${DATA}.yaml --gpus ${GPU} --exp ${EXP} --enc spt --num_tokens 10 --patch_size 16 --prompt plural --ckpt_used SDVPT_VLCounter_best

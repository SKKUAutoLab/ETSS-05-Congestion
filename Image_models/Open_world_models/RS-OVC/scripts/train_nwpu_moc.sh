torchrun --standalone --nnodes=1 --nproc-per-node=1 main.py --config_file config/cfg_nwpu_fused.py --datasets config/datasets_nwpu.json --mode fused
torchrun --standalone --nnodes=1 --nproc-per-node=1 main.py --config_file config/cfg_nwpu_rsft.py --datasets config/datasets_nwpu.json --mode rsft
torchrun --standalone --nnodes=1 --nproc-per-node=1 main.py --config_file config/cfg_nwpu_rs_only.py --datasets config/datasets_nwpu.json --mode rs_only

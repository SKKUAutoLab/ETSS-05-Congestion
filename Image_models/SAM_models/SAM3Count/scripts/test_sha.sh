rm -rf outputs/ShanghaiTech/part_A
mkdir -p outputs/ShanghaiTech/part_A
python scripts/evaluate_shanghaitech.py --num_gpus 2 --output_json outputs/ShanghaiTech/part_A/partA_results.json --summary_json outputs/ShanghaiTech/part_A/partA_summary.json --temp_dir temp_shanghai_partA_test --data_r data/ShanghaiTech --part A

rm -rf outputs/ShanghaiTech/part_B
mkdir -p outputs/ShanghaiTech/part_B
python scripts/evaluate_shanghaitech.py --num_gpus 2 --output_json outputs/ShanghaiTech/part_B/partB_results.json --summary_json outputs/ShanghaiTech/part_B/partB_summary.json --temp_dir temp_shanghai_partB_test --data_r data/ShanghaiTech --part B

rm -rf outputs/carpk
mkdir -p outputs/carpk
python scripts/evaluate_carpk.py --dataset_root data/CARPK/data --split test --num_gpus 2 --output_json outputs/carpk/results.json --summary_json outputs/carpk/summary.json

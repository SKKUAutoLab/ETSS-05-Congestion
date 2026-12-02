rm -rf outputs/penguin
mkdir -p outputs/penguin
python scripts/eval_penguins.py --output_file outputs/penguin/predictions.json --data_dir data/Penguins

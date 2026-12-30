cd CountGD-SDVPT/CountGD-SDVPT-test
python -u main_inference.py --output_dir test/ -c config/cfg_fsc147_val.py --eval --datasets config/datasets_fsc147_val.json --pretrain_model_path checkpoints/SDVPT_CountGD_best.pth --options text_encoder_type=checkpoints/bert-base-uncased  --simple_crop --num_exemplars 0
python -u main_inference.py --output_dir test/ -c config/cfg_fsc147_test.py --eval --datasets config/datasets_fsc147_test.json --pretrain_model_path checkpoints/SDVPT_CountGD_best.pth --options text_encoder_type=checkpoints/bert-base-uncased  --simple_crop --num_exemplars 0
cd ../..
cd CounTX-SDVPT
python test.py --data_split test --output_dir ./test_results --resume checkpoints/SDVPT_CounTX_best.pth
cd ..
cd VLCounter-SDVPT
bash scripts/test.sh FSC 0 logs
cd ..
cd CLIP-Count-SDVPT
CUDA_VISIBLE_DEVICES=0 python run.py --mode test --exp_name exp --batch_size 32 --dataset_type FSC --ckpt checkpoints/SDVPT_CLIPCount_best.ckpt
cd ..

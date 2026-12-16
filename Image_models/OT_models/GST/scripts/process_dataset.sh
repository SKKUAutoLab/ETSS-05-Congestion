python preprocess_dataset_ucf.py --origin-dir data/UCF-QNRF --data-dir data/UCF-Train-Val-Test
python preprocess_dataset_jhu.py --origin-dir data/jhu_crowd_v2.0 --data-dir data/JHU-Train-Val-Test
mkdir -p data/UCF-Train-Val-Test/train/gs_params
python 2dgs_counting_1gs_gsplat.py --config 'GS2D/config_qnrf_gsplat.yml'
python GS2D/process_gaussians.py

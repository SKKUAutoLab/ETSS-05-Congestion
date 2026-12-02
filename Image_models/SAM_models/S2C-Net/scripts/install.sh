pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu118
pip install pip==24.0 cython ninja setuptools==75.0 six packaging
pip install numpy==1.26.4 scikit-learn scikit-image opencv-python h5py pyyaml gdown ftfy regex yapf==0.40.1 yacs easydict tqdm einops tensorboard tensorboardX wandb imageio imageio-ffmpeg pandas matplotlib termcolor thop tabulate
git clone https://github.com/facebookresearch/sam2.git
mv sam2 sam
cd sam
pip install -e .
cd ..

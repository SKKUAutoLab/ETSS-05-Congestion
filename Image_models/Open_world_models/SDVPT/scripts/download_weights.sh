cd CountGD-SDVPT/CountGD-SDVPT-test
mkdir -p checkpoints
python download_bert.py
wget -P checkpoints https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha2/groundingdino_swinb_cogcoor.pth
wget -P checkpoints https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
cd checkpoints
gdown https://drive.google.com/u/0/uc?id=1RbRcNLsOfeEbx6u39pBehqsgQiexHHrI
gdown https://drive.google.com/u/0/uc?id=1ciNSWt1LkcGI6lXgZKSdKmr4_P0tjUF0
cd ../../..
cd CounTX-SDVPT
mkdir -p checkpoints
cd checkpoints
gdown https://drive.google.com/u/0/uc?id=1JLdRYroC87b1kpZGVWc2E2pbb3fSMF-a
cd ..
mkdir -p pretrained
cd pretrained
wget https://huggingface.co/laion/CLIP-ViT-B-16-DataComp.L-s1B-b8K/resolve/main/open_clip_pytorch_model.bin
cd ../..
cd VLCounter-SDVPT
mkdir -p pretrain
cd pretrain
wget https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt
cd ..
mkdir -p model_ckpt/FSC/exp_logs
cd model_ckpt/FSC/exp_logs
gdown https://drive.google.com/u/0/uc?id=1DD3zl3dIJyHjyemLLw24syWTDfhybRYY
cd ../../../..
cd CLIP-Count-SDVPT
mkdir -p checkpoints
cd checkpoints
gdown https://drive.google.com/u/0/uc?id=1zdIBieHzIJkbz-C-hs48kX-Pf-C4yYvQ
cd ../..

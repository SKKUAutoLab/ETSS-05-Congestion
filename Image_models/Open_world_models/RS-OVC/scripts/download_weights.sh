mkdir -p checkpoints
cd checkpoints
gdown https://drive.google.com/u/0/uc?id=1RbRcNLsOfeEbx6u39pBehqsgQiexHHrI
cd ..
wget -O checkpoint.pth https://huggingface.co/tamirshor/RSOVC/resolve/main/checkpoint.pth

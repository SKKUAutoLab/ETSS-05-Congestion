pip install torch==2.2.1 torchvision==0.17.1 torchaudio==2.2.1 --index-url https://download.pytorch.org/whl/cu118
pip install pip==24.0 cython ninja setuptools==75.0 six packaging
pip install -r requirements.txt
export CC=/usr/bin/gcc-11
cd CountGD-SDVPT/CountGD-SDVPT-test/models_inference/GroundingDINO/ops
python setup.py build install
python test.py
pip install git+https://github.com/facebookresearch/segment-anything.git
cd ../../../../..

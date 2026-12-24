gdown --fuzzy "https://drive.google.com/file/d/1TnenXS4yFicjo81NnmClfzgc8ltmmeBv/view"
unzip PairTally-Images-Only.zip
mv PairTally-Images-Only/* dataset/pairtally_dataset/images/
cd dataset
python verify_dataset.py
cd ..

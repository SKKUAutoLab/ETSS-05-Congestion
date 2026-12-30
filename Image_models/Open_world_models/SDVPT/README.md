# SDVPT

![arch](assets/arch.png)

## 1. Introduction

<!-- [ALGORITHM] -->

```BibTeX
@inproceedings{zhao2025sdvpt,
  title={SDVPT: Semantic-Driven Visual Prompt Tuning for Open-World Object Counting},
  author={Zhao, Yiming and Li, Guorong and Qing, Laiyun and Beheshti, Amin and Yang, Jian and Sheng, Quan Z and Qi, Yuankai and Huang, Qingming},
  booktitle={Proceedings of the 33rd ACM International Conference on Multimedia},
  pages={5413--5421},
  year={2025}
}
```

## 2. To install the environment, run the following script:
```shell
bash scripts/install_countgd.sh
bash scripts/install_countx.sh
```

## 3. To download weights, run the following script:
```shell
bash scripts/download_weights.sh
```

## 4. To train and test the model for the FSC-147 dataset, run the following scripts:
```shell
bash scripts/train_fsc147.sh
bash scripts/test_fsc147.sh
```

## 5. Acknowledgement
* [Eamon-0v0/SDVPT](https://github.com/Eamon-0v0/SDVPT)

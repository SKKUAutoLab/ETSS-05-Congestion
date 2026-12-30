# RS-OVC

![arch](assets/arch.png)

## 1. Introduction

<!-- [ALGORITHM] -->

```BibTeX
@article{shor2026rs,
  title={RS-OVC: Open-Vocabulary Counting for Remote-Sensing Data},
  author={Shor, Tamir and Leifman, George and Beryozkin, Genady},
  journal={arXiv preprint arXiv:2604.08704},
  year={2026}
}
```

## 2. To install the environment, run the following script:
```shell
bash scripts/install.sh
```

## 3. To download the dataset, run the following script:
```shell
bash scripts/download_dataset.sh
```

## 4. To download pretrained weights, run the following script:
```shell
bash scripts/download_weights.sh
```

## 5. To process the dataset, run the following script:
```shell
bash scripts/process_dataset.sh
```

## 6. To train and test the model for the NWPU-MOC dataset, run the following scripts:
```shell
bash scripts/train_nwpu_moc.sh
bash scripts/test_nwpu_moc.sh
```

## 7. Acknowledgement
* [tamirshor7/RS-OVC](https://github.com/tamirshor7/RS-OVC)

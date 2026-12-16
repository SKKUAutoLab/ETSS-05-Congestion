# S3

![arch](assets/arch.png)

## 1. Introduction

<!-- [ALGORITHM] -->

```BibTeX
@inproceedings{lin2021direct,
  title={Direct measure matching for crowd counting},
  author={Lin, Hui and Hong, Xiaopeng and Ma, Zhiheng and Wei, Xing and Qiu, Yunfeng and Wang, Yaowei and Gong, Yihong},
  booktitle={30th International Joint Conference on Artificial Intelligence (IJCAI 2021)},
  year={2021}
}
```

## 2. To process the dataset, run the following script:
```shell
bash scripts/process_dataset.sh
```

## 3. To train and test the model for JHU-Crowd++ and UCF-QNRF datasets, run the following scripts:
```shell
bash scripts/train_jhu.sh
bash scripts/train_ucf.sh
bash scripts/test_jhu.sh
bash scripts/test_ucf.sh
```

## 4. Acknowledgement
* [LoraLinH/Direct-Measure-Matching-for-Crowd-Counting](https://github.com/LoraLinH/Direct-Measure-Matching-for-Crowd-Counting)

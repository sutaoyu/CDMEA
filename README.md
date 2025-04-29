# CDMEA

The code of paper _**Mitigating Modality Bias in Multi-modal Entity Alignment from a Causal Perspective**_ [[arxiv](https://arxiv.org/abs/2504.19458)] in Proceedings of SIGIR 2025.

<p align="center">
  <img src="CDMEA.jpg" alt="CDMEA" width="1000">
</p>


## Code
- I will strive to release a more detailed code version to GitHub before the SGGIR 2025 conference (**Deadline: 13 July 2025**), and provide specific hardware parameters and environment configurations.


## Env

Run the following command to create the required conda environment:

```
conda env create -f environment.yml -n CDMEA
```

## Datasets

### Cross-KG datasets

The original cross-KG datasets (FB15K-DB15K/YAGO15K) comes from [MMKB](https://github.com/mniepert/mmkb), in which the image embeddings are extracted from the pre-trained VGG16. We use the image embeddings provided by [MMKB](https://github.com/mniepert/mmkb#visual-data-for-fb15k-yago15k-and-dbpedia15k). Place `mmkb-datasets` directory  in the `data` directory.

### Bilingual datasets

The multi-modal version of DBP15K dataset comes from the [EVA](https://github.com/cambridgeltl/eva) repository, and the folder `pkls` of DBP15K image features should be downloaded according to the guidance of EVA repository, and the downloaded folder `pkls` is placed in the `data` directory of this repository.

## How to run script

### Cross-KG
```
bash run_fbdb.sh
bash run_fbyg.sh
```

### Bilingual datasets
```
bash run_dbp_zh_en.sh
bash run_dbp_ja_en.sh
bash run_dbp_fr_en.sh
```


## prediction results

- The prediction results will save in `save_pkl` directory


## Acknowledgement

We appreciate [MCLEA](https://github.com/lzxlin/MCLEA), [MEAformer](https://github.com/zjukg/MEAformer), [UMAEA](https://github.com/zjukg/umaea), [SimDiff](https://github.com/ranlislz/SimDiff), [DESAlign](https://github.com/wyy-code/desalign), [IBMEA](https://github.com/sutaoyu/IBMEA), [LoginMEA](https://github.com/sutaoyu/LoginMEA), [PCMEA](https://github.com/Bubble-bubble77/PCMEA),[EVA](https://github.com/cambridgeltl/eva), [MMEA](https://github.com/liyichen-cly/MMEA), [KECG](https://github.com/THU-KEG/KECG),  and many other related works for their open-source contributions.
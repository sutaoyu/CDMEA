# CDMEA

The code of paper _**Mitigating Modality Bias in Multi-modal Entity Alignment from a Causal Perspective**_ [[ACM SIGIR 2025](https://dl.acm.org/doi/10.1145/3726302.3730037)][[arxiv](https://arxiv.org/abs/2504.19458)] in Proceedings of SIGIR 2025.

<p align="center">
  <img src="CDMEA.jpg" alt="CDMEA" width="1000">
</p>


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
bash run.sh
```

### Bilingual-KG
```
bash run_dbp.sh
```

## logs

- The training log will save in the `logs` directory

- **We add our model SOTA log file to the `logs` directory.**

```
fb_db_20_ratio.log
fb_db_50_raito.log
fb_db_80_ratio.log
fb_yg_20_ratio.log
fb_yg_50_ratio.log
fb_yg_80_ratio.log
dbp_zh_en_30ratio.log
dbp_ja_en_30ratio.log
dbp_fr_en_30ratio.log
```

## prediction results

- The prediction results will save in `save_pkl` directory


## Hyper-parameters

| Hyper-parameters              | Best setting | Search space                   |
|-------------------------------|--------------|--------------------------------|
| Batch size                    | 1000         | 500, 750, 1000, 1500, 2000     |
| Train epoch                   | 200          | 100, 150, 200, 250, 300, 350   |
| Learning rate                 | 5e-4         | 1e-4, 5e-4, 1e-3, 5e-3, 1e-2   |
| GAT input hidden dimension    | 300          | 200, 300, 400, 500             |
| Graph layer                   | 2            | 1, 2, 3, 4, 5                  |
| Graph feature size            | 300          | 100, 200, 300, 400, 500        |
| Visual feature size           | 100          | 50, 100, 200, 300, 400, 500    |
| $\beta$ in Eq.(23)            | 0.2          | 0.0, 0.1, 0.2, 0.3, 0.4 ~ 0.9  |



## Citation

If you use this model or code, please cite it as follows:

```
@inproceedings{CDMEA,
  author       = {Taoyu Su and
                  Jiawei Sheng and
                  Duohe Ma and
                  Xiaodong Li and
                  Juwei Yue and
                  Mengxiao Song and
                  Yingkai Tang and
                  Tingwen Liu},
  editor       = {Nicola Ferro and
                  Maria Maistro and
                  Gabriella Pasi and
                  Omar Alonso and
                  Andrew Trotman and
                  Suzan Verberne},
  title        = {Mitigating Modality Bias in Multi-modal Entity Alignment from a Causal
                  Perspective},
  booktitle    = {Proceedings of the 48th International {ACM} {SIGIR} Conference on
                  Research and Development in Information Retrieval, {SIGIR} 2025, Padua,
                  Italy, July 13-18, 2025},
  pages        = {1186--1196},
  publisher    = {{ACM}},
  year         = {2025},
  url          = {https://doi.org/10.1145/3726302.3730037},
  doi          = {10.1145/3726302.3730037},
  timestamp    = {Sat, 09 Aug 2025 12:14:04 +0200},
  biburl       = {https://dblp.org/rec/conf/sigir/SuSMLYSTL25.bib},
  bibsource    = {dblp computer science bibliography, https://dblp.org}
}
```


## Acknowledgement

We appreciate [MCLEA](https://github.com/lzxlin/MCLEA), [MEAformer](https://github.com/zjukg/MEAformer), [UMAEA](https://github.com/zjukg/umaea), [SimDiff](https://github.com/ranlislz/SimDiff), [DESAlign](https://github.com/wyy-code/desalign), [IBMEA](https://github.com/sutaoyu/IBMEA), [LoginMEA](https://github.com/sutaoyu/LoginMEA), [PCMEA](https://github.com/Bubble-bubble77/PCMEA),[EVA](https://github.com/cambridgeltl/eva), [MMEA](https://github.com/liyichen-cly/MMEA), [KECG](https://github.com/THU-KEG/KECG),  and many other related works for their open-source contributions.


## Hidden Bonus

- CCF-A class paper hack✨: When using open-source code, take a moment to star the repo ⭐ and cite the paper 📌. You boost your score, we get hyped. Total win!

- 发CCF-A类论文的**隐藏攻略**：你点过的Star⭐是作者代码被看见的星光，你写的引用📌是作者科研价值的盖章认证。毕竟谁会拒绝一个主动给代码打call的学术新星呢？
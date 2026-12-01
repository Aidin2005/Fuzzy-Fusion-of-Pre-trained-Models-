# Fuzzy Fusion of Pre-trained Models for Brain-Tumour MRI Classification

Code, executed notebooks and extracted results of a controlled study of **fuzzy fusion of pre-trained deep networks**
for four-class brain-tumour MRI classification (glioma, meningioma, pituitary tumour, no tumour). The accompanying
manuscript is in preparation.

The study asks a simple question: when ensembles of fine-tuned networks are fused with fuzzy logic, where does any
gain come from? Ten fusion methods are compared on **identical predictions** of three backbones (ResNet-50, ViT-B/16,
ConvNeXt-T) after removing exact and near-duplicate images from the public corpus, on clean test images and under
image corruptions that were either used to fit the fusion (*seen*) or never used for fitting (*unseen*).

## Key results

Test accuracy (%) on 1,408 de-duplicated test images; corruption columns are means over 6 (seen: Gaussian
noise, Gaussian blur) and 9 (unseen: JPEG compression, low contrast, bias field) conditions. One training seed (42).

| Method | Clean | Seen corruptions | Unseen corruptions |
|---|---:|---:|---:|
| ResNet-50 | 91.8 | 53.0 | 78.2 |
| ViT-B/16 | 95.0 | 85.8 | 90.8 |
| ConvNeXt-T | 94.4 | 69.1 | 81.2 |
| Soft voting (mean) | 94.8 | 78.2 | 86.0 |
| Majority vote | 94.5 | 75.0 | 84.7 |
| Weighted mean | 95.0 | 85.8 | 90.8 |
| Most-confident model | 94.5 | 81.4 | 88.1 |
| Stacking (logistic regression) | 94.8 | 90.1 | 90.3 |
| Stacking (logistic regression + quality) | 95.0 | 90.9 | 91.8 |
| Choquet fuzzy integral | 94.8 | 82.2 | 88.9 |
| Sugeno fuzzy integral | 94.7 | 82.8 | 89.4 |
| Zero-order TSK weighting | 94.7 | 85.4 | 89.6 |
| **FRS: first-order TSK rule-based stacking** | 95.2 | 91.3 | 91.3 |
| FRS with a single rule (no fuzzy partition) | 95.2 | 91.0 | 92.4 |

- **Clean images:** no fusion method was meaningfully more accurate than the best single backbone, ViT-B/16
  (95.0%); the best, FRS, reached 95.2%
  (9 vs 6 discordant test images, exact McNemar p = 0.61).
- **Corrupted images:** gains came from *learning* the combination (stacking), not from fuzzy aggregation; the
  Choquet and Sugeno fuzzy integrals were less accurate than ViT-B/16 alone.
- **Fuzzy partition:** in five re-fits of the fusion stage, the fuzzy partition of FRS never improved accuracy
  reliably and lowered it on unseen corruptions in four of them; FRS was less accurate than plain stacking on unseen
  corruptions in all five re-fits (image-clustered bootstrap intervals).
- **Data hygiene:** 2,609 of 7,200 images in the public corpus had an exact or near copy,
  and 935 training images were copies of test images; all were removed before training.

## Repository structure

```
├── src/                    # experiment code
│   ├── config.py           #   all settings in one place
│   ├── data.py             #   download, duplicate removal, train/val/test split
│   ├── corruptions.py      #   5 corruption types x 3 severities, image-quality descriptors
│   ├── train.py            #   fine-tuning of the backbones, logit extraction
│   ├── fusion.py           #   all fusion methods: fixed, learned, fuzzy integrals, TSK (zero- and first-order), Mamdani
│   ├── metrics.py          #   accuracy, F1, ECE, NLL, Brier, AURC, bootstrap, McNemar
│   ├── experiment.py       #   full experiment -> tables
│   └── plots.py            #   figures
├── notebooks/              # notebooks to run on Google Colab (outputs cleared)
│   ├── 01_train_and_extract.ipynb   # GPU: data, fine-tuning, logits for all conditions
│   └── 02_fusion_experiments.ipynb  # CPU: fusion methods, tables, figures
├── results/
│   ├── colab_v2/           #   the executed notebooks of the reported run, with all outputs
│   ├── preds/preds_seed42.npz  # logits of all backbones under all conditions (validation and test)
│   ├── tables/seed42/      #   per-condition metrics of every method in the reported run
│   ├── splits.csv          #   cleaned file list with the train / val / test assignment
│   └── dedup_report.json   #   duplicate-removal report
├── analysis/               # every number of the study, extracted from the executed notebooks
│   ├── data/               #   CSV / JSON (summary tables, significance tests, ablation, rules, ...)
│   └── scripts/            #   extract_results.py, refit_fusion.py, make_tables.py, make_figures.py
├── scripts/                # smoke_test.py (runs the whole pipeline on synthetic data), build_notebooks.py
└── requirements.txt
```

## Data

The [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
(Nickparvar, Kaggle) is downloaded automatically by notebook 01 via `kagglehub`; it is not redistributed here.
Images linked by identical files (MD5) or by a root-mean-square difference of at most 0.03 between 32x32 grey-scale
thumbnails form duplicate groups. Groups with conflicting labels are removed, one image per group is kept, and every
training image that duplicates a test image is removed. The final split has 3,421 training,
604 validation and 1,408 test images. The corpus has no patient identifiers, so the split is
free of near-duplicates but not patient-disjoint. `results/splits.csv` lists every image with its split; paths are
those of the Kaggle copy used in the run (`/kaggle/input/brain-tumor-mri-dataset/...`).

## Method in brief

- **Backbones:** ImageNet-pre-trained ResNet-50 (torchvision), ViT-B/16 and ConvNeXt-T (timm), fully fine-tuned,
  temperature-scaled on clean validation images.
- **Corruptions:** Gaussian noise and blur (*seen*, used to fit the fusion methods); JPEG compression, low contrast and
  MRI-like bias field (*unseen*, test only); three severities each.
- **Fusion methods:** soft voting, majority vote, most-confident model, weighted mean, stacking (logistic regression,
  with and without image-quality descriptors), Choquet and Sugeno fuzzy integrals (Sugeno lambda-measure), zero-order
  TSK weighting, and **FRS**, a first-order Takagi-Sugeno-Kang system whose 16 fuzzy rules over sharpness, noise,
  contrast and model consensus each hold a local stacking model; with a single rule FRS is ordinary stacking, which
  gives a built-in ablation of the fuzzy partition.
- **Abstention:** an expert Mamdani system that estimates the risk of an error, compared with 1 - max probability.
- **Evaluation:** accuracy, macro-F1, ECE, NLL, AURC; bootstrap confidence intervals and exact McNemar tests.

## Reproducing

**1. Training and predictions (Google Colab, T4 GPU, about 40-60 min per seed).** Upload this repository folder to
Google Drive, open `notebooks/01_train_and_extract.ipynb` in Colab, choose a T4 GPU and run all cells; then run
`notebooks/02_fusion_experiments.ipynb` (CPU is enough). The notebooks find the project folder on Drive automatically.
Seeds are set in `src/config.py` (`seeds: tuple = (42,)`; use `(42, 43, 44)` for mean and standard deviation).
DataLoader warnings such as `can only test a child process` in the Colab logs are harmless.

**2. Numbers and figures of the study (CPU, seconds).**

```bash
pip install numpy pandas matplotlib
cd analysis
python scripts/extract_results.py   # executed notebooks -> data/ (with consistency checks)
python scripts/refit_fusion.py      # saved predictions -> five re-fits of the fusion stage, clustered intervals (~2 min; needs torch)
python scripts/make_tables.py       # data/ -> tables/ (LaTeX tables and number macros)
python scripts/make_figures.py      # data/ -> figures/
```

**3. Code check without GPU or dataset.**

```bash
pip install -r requirements.txt
python -m scripts.smoke_test
```

## Limitations

One training seed for the backbones (the fusion stage was re-fitted five times; gradient-trained fuzzy fusion varies
by more than a point between fits); one public corpus without patient identifiers (adjacent slices of a patient can occur in both
training and test data); synthetic rather than real scanner artefacts. See the manuscript for details.

## Citation

Citation information is in [`CITATION.cff`](CITATION.cff); the reference to the paper will be added on publication.

## Authors

**Aidin Turdukulov** and **Ahmad Sarosh**, Department of Applied Mathematics and Informatics, Faculty of
Engineering and Informatics, Alatoo International University, Bishkek, Kyrgyzstan.

Parts of the code and documentation were developed with the assistance of Claude (Anthropic); the authors reviewed
all code and results.

## License

Code: [MIT](LICENSE). The dataset is subject to the terms of its original authors.

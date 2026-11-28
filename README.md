<div align="center">
# DeepCBIR
 
**Content-Based Image Retrieval with pretrained CNN descriptors**
 
A reproducible benchmark of lightweight and classic backbones on **Corel (1K / 5K / 10K)**, **CIFAR-100** and **Paris6k**.
 
![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-torchvision-ee4c2c) ![Streamlit](https://img.shields.io/badge/app-Streamlit-ff4b4b) ![License](https://img.shields.io/badge/license-MIT-green)
 
*Master 2 SID · USTO-MB · module IRDM (Indexation et recherche de données multimédia).
The generated report, web app and static site are in French.*
 
</div>
![Top-10 retrieval example](docs/img/recherche_corel1k_q89.png)
<p align="center"><sub>Corel-1K, query n°89 (class <i>africans</i>), ResNet-50. Top-10 with cosine (top row) and Euclidean (bottom row); green = same class, red = other class.</sub></p>
---
 
## Table of contents
1. [Goal](#goal) · 2. [Databases](#databases) · 3. [Networks](#networks) · 4. [Pipeline](#pipeline) · 5. [Quick start](#quick-start)
6. [Results](#results) · 7. [Web app](#web-app) · 8. [Repository layout](#repository-layout) · 9. [Notes and limitations](#notes-and-limitations) · 10. [License](#license)
## Goal
Given a query image, retrieve the most similar images of a database **using only deep features, without any fine-tuning**, then measure the quality of the retrieval. The project compares:
 
- **5 ImageNet-pretrained networks**: SqueezeNet 1.1, MobileNetV3-Small, ResNet-18, ResNet-50, VGG-16;
- **2 similarity measures**: cosine vs Euclidean distance;
- **5 databases** of different size and difficulty;
- **metrics**: Precision-Recall curve, AP / mAP, P@K, R@K, globally, per class and per database, plus confusion matrices.
That is **50 configurations** (5 networks × 2 measures × 5 databases) evaluated with a leave-one-out protocol.
 
## Databases
 
| Database | Images | Classes | Content |
|---|---:|---:|---|
| Corel-1K | 1,000 | 10 | scenes and objects (africans, beaches, buses, dinosaurs…), 100 images per class |
| Corel-5K | 5,000 | 50 | same family, classes named `0…49` |
| Corel-10K | 10,000 | 100 | same family, classes named `0…99`, smallest images (≈124×102 px) |
| CIFAR-100 | 10,000 | 100 | 32×32 objects upscaled to 224 px (strong domain shift) |
| Paris6k | 6,392 | 11 + `general` | Parisian landmarks + a distractor class (never used as a query) |
 
> Relevance means *same class*. The 60,000-image variant of CIFAR-100 is also declared in `config.py` (`cifar100_all`); the results below use the 10,000-image configuration.
 
<p align="center">
  <img src="results\figures\echantillon_corel1k.png" width="48%"/> <img src="docs/img/echantillon_paris6k.png" width="48%"/><br/>
  <sub>Samples of Corel-1K and Paris6k.</sub>
</p>
<p align="center">
  <img src="results\figures\pretraitement_corel1k.png" width="85%"/><br/>
  <sub>Preprocessing: original → resized 224×224 → ImageNet-normalised (rescaled for display).</sub>
</p>
<p align="center">
  <img src="results\figures\etape1_formats.png" width="85%"/><br/>
  <sub>Image width (px) and file size (KB) per database (log scale): the formats are very heterogeneous.</sub>
</p>
## Networks
 
| Network | Family | Extraction layer | Dim. | Params (M) | Time (ms/img, CPU) |
|---|---|---|---:|---:|---:|
| SqueezeNet 1.1 | lightweight | Fire modules + global average pooling | 512 | 0.7 | 9.9 |
| MobileNetV3-Small | lightweight | features + avgpool | 576 | 0.9 | 4.4 |
| ResNet-18 | classic | global average pooling (`fc` = Identity) | 512 | 11.2 | 32.5 |
| ResNet-50 | classic | global average pooling (`fc` = Identity) | 2048 | 23.5 | 87.2 |
| VGG-16 | classic | `fc7` (after ReLU) | 4096 | 134.3 | 227.8 |
 
Timings are indicative (average over the five databases, CPU, inference only).
 
## Pipeline
 
| Step | Script | What it does |
|---|---|---|
| 0 | `etape0_planification.py` | Benchmarks *your* machine and proposes a plan that fits a time budget |
| 1 | `etape1_preparation.py` | Scans databases, 224×224 resize + ImageNet normalisation, coverage report |
| 2 | `etape2_extraction.py` | Offline indexing: one feature vector per image (resumable, checkpoint every ~1000 images) |
| 3 | `etape3_recherche.py` | Online retrieval: Top-K for a query, cosine vs Euclidean |
| 4 | `etape4_evaluation.py` | PR curves, mAP, P@K, R@K, per-class AP, confusion matrices (incremental) |
| 5 | `etape5_rapport.py` | Full report (Markdown + standalone HTML) |
| 6 | `etape6_site_html.py` | Offline multi-page HTML site, one page per stage (also runs step 7) |
| 7 | `etape7_pdf.py` | Result images (PNG) for every stage + complete PDF report and one PDF per stage |
| – | `app.py` | Interactive Streamlit web app |
| – | `experience.py` | Random-sample experiment (random classes and images, seed shown) |
 
**Similarity** (query `q`, image `x`, feature vectors `f`):
 
```
d_cos(q, x) = 1 - (f_q · f_x) / (||f_q|| · ||f_x||)        d_L2(q, x) = ||f_q - f_x||_2
```
 
**Metrics**: `P@K = (#relevant in top K) / K`, `R@K = (#relevant in top K) / n_rel`, `AP = mean of P@k over the ranks k of relevant images`, `mAP = mean of AP over all queries`. Precision-Recall curves use interpolated precision at 11 recall levels, averaged over queries.
 
### Step 2 — extracted descriptors
 
<p align="center">
  <img src="results\figures\etape2_temps.png" width="85%"/><br/>
  <sub>Time per image and total extraction time per database.</sub>
</p>
<p align="center">
  <img src="results\figures\etape2_normes.png" width="42%"/> <img src="results\figures\etape2_separabilite.png" width="55%"/><br/>
  <sub>Left: L2 norms of the descriptors (Corel-1K). Right: separability = mean cosine between same-class images minus mean cosine between different classes.</sub>
</p>
<p align="center">
  <img src="results\figures\etape2_pca_corel1k.png" width="42%"/> <img src="results\figures\etape3_distances_corel1k.png" width="55%"/><br/>
  <sub>Corel-1K, ResNet-50: 2-D PCA of the descriptors, and distribution of cosine distances from a query to relevant vs non-relevant images.</sub>
</p>
## Quick start
 
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
 
python etape0_planification.py --budget-min 90      # pick a plan for your machine
python etape1_preparation.py
python etape2_extraction.py --models squeezenet1_1 mobilenet_v3_small resnet18 resnet50 vgg16
python etape3_recherche.py --dataset corel1k --model resnet50 --query-idx 89 --k 10
python etape4_evaluation.py
python etape6_site_html.py                          # open results/site/index.html
streamlit run app.py
```
 
**Data layout.** Datasets are *not* in the repository. Put them next to the repository folder (or set the `CBIR_DATA_DIR` environment variable):
 
```
MiniProject/
├── CIFAR100/TEST/<class>/*.png
├── Corel-1K/  Corel-5K/  Corel-10K/        (<class>/*.jpg|jpeg)
├── paris/paris_1/  paris/paris_2/          (paris_<class>_NNNNNN.jpg)
└── deep-cbir/                              <- this repository
```
 
**Speed and reproducibility.** Each image is decoded once for all models; `channels_last`, all CPU cores, automatic GPU. Interrupt anytime (or use `--time-limit-min`) and rerun the same command: it resumes. Evaluation is incremental, the random seed is fixed, and a query never retrieves itself (leave-one-out).
 
## Results
 
### mAP (cosine) per network and database
 
| Network | Corel-1K | Corel-5K | Corel-10K | CIFAR-100 | Paris6k | Mean |
|---|---:|---:|---:|---:|---:|---:|
| SqueezeNet 1.1 | 0.800 | 0.203 | 0.360 | 0.101 | 0.225 | 0.338 |
| MobileNetV3-Small | 0.812 | 0.208 | 0.390 | 0.168 | 0.251 | 0.366 |
| ResNet-18 | 0.884 | 0.252 | 0.454 | 0.167 | 0.264 | 0.404 |
| **ResNet-50** | **0.933** | **0.321** | **0.585** | **0.208** | **0.311** | **0.472** |
| VGG-16 | 0.893 | 0.243 | 0.435 | 0.142 | 0.267 | 0.396 |
 
<p align="center">
  <img src="results\figures\rapport_map_barres.png" width="100%"/><br/>
  <sub>mAP per database: cosine (blue) vs Euclidean (orange).</sub>
</p>
<p align="center">
  <img src="docs/img/pr_cosinus.png" width="85%"/><br/>
  <sub>Mean Precision-Recall curves (cosine), five networks on the five databases.</sub>
</p>
### Main findings
- **ResNet-50 + cosine is the best configuration on all 5 databases** (mAP 0.933 on Corel-1K, 0.585 on Corel-10K, 0.311 on Paris6k, 0.208 on CIFAR-100).
- **Cosine beats Euclidean in mAP in all 25 (database, network) pairs**, by +1.2 % to +29.5 % (about +23.6 % on average for VGG-16).
- **MobileNetV3-Small is about 52× faster than VGG-16** at extraction (4.4 vs 227.8 ms/image) for a moderate loss of mAP.
- The **task matters more than the network**: ResNet-50's mAP goes from 0.933 (10 scene classes) to 0.208 (100 tiny object classes), a ×4.5 drop, while switching network changes mAP by a factor of 1.2 to 2.1.
- On Paris6k, P@10 reaches 0.70 (ResNet-50) while mAP is 0.31: the first results are good, far-away relevant images are ranked poorly. The *eiffel* class is hard because many «general» distractors are also views of the tower.
<p align="center">
  <img src="docs/img/map_heatmap.png" width="60%"/><br/>
  <sub>mAP heat map (cosine): networks × databases.</sub>
</p>
<p align="center">
  <img src="results\figures\etape4_cos_euc.png" width="70%"/> <br/>
  <sub>Absolute mAP gap cosine − Euclidean (positive everywhere).</sub>
</p>
<p align="center">
  <img src="results\figures\rapport_compromis.png" width="60%"/> <br/>
  <sub>Accuracy / speed trade-off (point size = descriptor dimension).</sub>
</p>
<p align="center">
  <img src="results\figures\etape4_precision_k.png" width="55%"/> <br/>
  <sub>Precision@K (cosine) for K from 1 to 50, on every database.</sub>
</p>
### Per-class analysis
 
<p align="center">
  <img src="results\figures\rapport_classes_corel1k.png" width="60%"/> <img src="results\figures\rapport_classes_paris6k.png" width="60%"/><br/>
  <sub>AP per class and per network (cosine), Corel-1K and Paris6k.</sub>
</p>
<p align="center">
  <img src="results\figures\rapport_confusion_corel1k.png" width="42%"/> <img src="results\figures\rapport_confusion_paris6k.png" width="42%"/><br/>
  <sub>Confusion matrices (ResNet-50, cosine, 10 nearest neighbours): Corel-1K and Paris6k.</sub>
</p>
### More retrieval examples
 
![Paris6k example](docs/img/recherche_paris6k_q409.png)
<p align="center"><sub>Paris6k, query n°409 (<i>eiffel</i>): most red results labelled «general» are actually views of the Eiffel Tower.</sub></p>
![CIFAR-100 example](docs/img/recherche_cifar100_q4852.png)
<p align="center"><sub>CIFAR-100, query n°4852 (<i>motorcycle</i>): 7 results out of 8 are correct with both measures.</sub></p>
> Full numbers (50 configurations, per-class tables, random-sample experiments) are in the French report `Rapport_Mini-Projet_CBIR.pdf` and are regenerated locally into `results/`.
 
## Web app
`streamlit run app.py` — grouped sidebar navigation:
 
- **Accueil**, **Expérience sur échantillon** (random draw or manual choice of classes and images; table of P@10, mAP max and mAP mean per class);
- **Recherche d'images** with three ways to choose the query (native file dialog via `dialogue.py`, browse the database, browser upload). It shows P@K, R@K, AP, R-precision, rank of the first relevant image, per-query PR curves, the class predicted by K-neighbour vote, a cross-model consensus (Jaccard agreement + RRF fusion) and a robustness test (rotation, crop, blur, noise, JPEG);
- **Résultats globaux**, **Courbes Précision-Rappel**, **Comparaison par classe**, **Matrices de confusion**, **Comparaisons croisées**;
- **Le projet** (architecture, technologies, formulas) and **Étapes du pipeline** (one results page per script).
Random-sample experiment from the command line: `python experience.py --dataset corel10k --classes 20 --seed 7` (CSV saved in `results/experiences/`).
 
Theme in `.streamlit/config.toml` and `ui.py`. Run `python design_check.py` after any style change to check the generated CSS and sources against the design rules.
 
## Repository layout
 
```
.
├── config.py  common.py                  shared configuration, preprocessing, models, distances
├── etape0_…etape7_*.py                   pipeline (see table above)
├── experience.py  recherche_eval.py      random-sample experiment, per-query evaluation tools
├── app.py  pages_*.py  page_experience.py  ui.py  dialogue.py  analyses.py   Streamlit app
├── design_check.py                       style checker
├── assets/                               favicon, icons (Phosphor, MIT)
├── docs/img/                             images used in this README
└── requirements.txt  .streamlit/config.toml
```
 
## Notes and limitations
- Features are used as-is (no fine-tuning, no PCA / whitening); relevance means *same class*, which is an approximation.
- CIFAR-100 images are upscaled from 32 to 224 px.
- Timings are measured on CPU under uncontrolled conditions: read them as orders of magnitude.
- Datasets and generated results (`workdir/`, `results/`) are not versioned; pretrained weights are downloaded by torchvision.
## Author
**Bouzar Rahma** — Master 2 SID, USTO-MB.
 

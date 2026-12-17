# 🤖 Prodigy InfoTech — Machine Learning & Computer Vision Internship (`PRODIGY_ML`)

[![Internship](https://img.shields.io/badge/Prodigy%20InfoTech-ML%20Engineer%20Intern-0EA5E9?style=for-the-badge)](https://github.com/umashankar1735/PRODIGY_ML)
[![Python](https://img.shields.io/badge/Python-Scikit--Learn%20%7C%20TensorFlow%20%7C%20OpenCV-1E293B?style=for-the-badge&logo=python&logoColor=white)](./PRODIGY_ML_1)
[![Jupyter](https://img.shields.io/badge/Format-Jupyter%20Notebooks-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](#-repository-structure)

Consolidated monorepo uniting all **four end-to-end Machine Learning and Computer Vision projects** built during the **Prodigy InfoTech** Machine Learning Engineering Internship (**Aug 2024 – Sep 2024**), merged from the original task repositories with full commit history preserved.

---

## Repository Structure

```text
PRODIGY_ML/
├── PRODIGY_ML_1/                      # Task 01: House Price Regression
│   ├── PRODIGY_ML_1.ipynb             # LinearRegression training, evaluation & scatter visualization
│   └── README.md                      # Task 01 documentation
├── PRODIGY_ML_2/                      # Task 02: Retail Customer Segmentation
│   ├── PRODIGY_ML_2.ipynb             # StandardScaler + 5-cluster K-Means & centroid plot
│   └── README.md                      # Task 02 documentation
├── PRODIGY_ML_3/                      # Task 03: Cats vs. Dogs Image Classifier
│   ├── PRODIGY_ML_3.ipynb             # HOG feature extraction + RBF SVM classifier & inference
│   └── README.md                      # Task 03 documentation
├── PRODIGY_ML_4/                      # Task 04: Hand Gesture Recognition CNN
│   ├── PRODIGY_ML_4.ipynb             # 3-block Conv2D CNN + Data Augmentation & live predictor
│   └── README.md                      # Task 04 documentation
├── .gitignore                         # Ignores caches, checkpoints, OS metadata & virtualenvs
└── README.md                          # Unified monorepo guide
```

---

## Projects Summary & Verified Metrics

| Task | Directory | Problem Type | Model & Feature Engineering | Dataset & Split | Verified Output Metrics |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **01** | [`PRODIGY_ML_1/`](./PRODIGY_ML_1) | Supervised Regression | `LinearRegression` over `GrLivArea`, `BedroomAbvGr`, `FullBath` -> `SalePrice` | Kaggle House Prices (Ames, Iowa) · `80 / 20` split (`random_state=42`) | **MSE:** `2,806,426,667.25`<br>**$R^2$ Score:** `0.6341` |
| **02** | [`PRODIGY_ML_2/`](./PRODIGY_ML_2) | Unsupervised Clustering | `StandardScaler` + `KMeans(n_clusters=5, random_state=0)` over `Gender`, `Age`, `Annual Income`, `Spending Score` | Kaggle Mall Customers (`Mall_Customers.csv`) | **5 Distinct Customer Segments** + inverse-scaled centroid visualization |
| **03** | [`PRODIGY_ML_3/`](./PRODIGY_ML_3) | Binary Image Classification | `skimage.feature.hog` (`orientations=9`, `pixels_per_cell=(8,8)` -> `1,764`-dim vector) + `SVC(kernel='rbf', C=1.0, gamma='scale')` | Kaggle Dogs vs. Cats (`2,000` loaded `64×64` images · `1,600` train / `400` test) | **SVM Test Accuracy:** `77.00%`<br>Includes single-image `predict_image()` helper |
| **04** | [`PRODIGY_ML_4/`](./PRODIGY_ML_4) | Multi-Class Vision Deep Learning | 3-Block CNN (`Conv2D 32 -> 64 -> 128`, `MaxPooling2D`, `Dense 128`, `Dropout 0.5`, Softmax) + `ImageDataGenerator` + `EarlyStopping` | LeapGestRecog (`2,000` grayscale `128×128×1` images · `1,280` train / `320` val / `400` test) | **Test Accuracy:** `94.25%`<br>**Test Loss:** `0.1294`<br>Saves `hand_gesture_model.h5` |

---

## Task-by-Task Deep Dive

### Task 01 — House Price Prediction (`PRODIGY_ML_1`)
- **Objective:** Predict residential property `SalePrice` using key structural features (`GrLivArea`, `BedroomAbvGr`, `FullBath`).
- **Pipeline:** Archive extraction (`house-prices-advanced-regression-techniques.zip`) -> feature subsetting & `dropna()` cleaning -> `80/20` train-test split -> `sklearn.linear_model.LinearRegression` -> Actual vs. Predicted scatter plot against living area square footage.

### Task 02 — Customer Segmentation (`PRODIGY_ML_2`)
- **Objective:** Discover actionable retail shopper cohorts from demographics, annual income (`k$`), and spending score (`1–100`).
- **Pipeline:** `CustomerID` drop + `Gender` binary encoding (`Male: 0`, `Female: 1`) -> z-score standardization via `StandardScaler` -> `KMeans(n_clusters=5)` -> per-cluster `mean` and `count` profiling tables -> scatter plot with inverse-transformed cluster centroids.

### Task 03 — Cats vs. Dogs Classification (`PRODIGY_ML_3`)
- **Objective:** Distinguish cat and dog images without deep CNN weights using classical computer vision + kernel methods.
- **Pipeline:** OpenCV image ingestion resized to `64×64` -> Histogram of Oriented Gradients (`HOG`) extraction producing a `(2000, 1764)` feature matrix -> `80/20` split (`1,600` train / `400` test) -> RBF-kernel `SVC` achieving **`77.00%`** accuracy -> `predict_image(image_path, model)` inference tested on held-out samples.

### Task 04 — Hand Gesture Recognition (`PRODIGY_ML_4`)
- **Objective:** Recognize multi-class hand gestures for touchless human-computer interaction.
- **Pipeline:** Grayscale resize (`128×128×1`) + pixel normalization (`[0, 1]`) across `2,000` LeapGestRecog frames -> stratified `1,280 / 320 / 400` train/val/test splits -> 3-stage `Conv2D + MaxPooling2D` backbone with `ImageDataGenerator` (`rotation_range=20`, `width/height_shift=0.2`, `horizontal_flip=True`) and `EarlyStopping(patience=3, restore_best_weights=True)` -> **`94.25%` test accuracy** -> persisted to `hand_gesture_model.h5` with `predict_gesture()` helper.

---

## Setup & Running Locally

### 1. Clone the Combined Repository

```bash
git clone https://github.com/umashankar1735/PRODIGY_ML.git
cd PRODIGY_ML
```

### 2. Create Environment & Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pandas numpy scikit-learn scikit-image matplotlib seaborn opencv-python tensorflow jupyter
```

### 3. Open Any Task Notebook

```bash
jupyter notebook PRODIGY_ML_1/PRODIGY_ML_1.ipynb
```

> **Path Note for Notebooks:** Tasks 01–04 originally trained against local Kaggle dataset downloads (such as `house-prices-advanced-regression-techniques.zip`, `customer-segmentation-tutorial-in-python.zip`, and `dogs-vs-cats` / `leapGestRecog` directories). Update the dataset file paths at the top cell of each notebook to match your local download location before re-executing.

---

## Author

- **Kesireddi Sai Uma Shankar** — *Junior Machine Learning Engineer Intern, Prodigy InfoTech (Aug 2024 – Sep 2024)*
- GitHub: [@umashankar1735](https://github.com/umashankar1735)
- LinkedIn: [Sai Uma Shankar Kesireddi](https://www.linkedin.com/in/sai-uma-shankar-kesireddi-3b10a3259)
- Email: `ksaiumashankar@gmail.com`

# Exploring a New Classification Algorithm

A comparison of **K-Nearest Neighbors (KNN)**, **Support Vector Machines (SVM)** with multiple kernels, and **Random Forest** on the classic Iris dataset — with a deep dive into how Random Forest works, its strengths, and its limitations.

## 📋 Overview

This project implements and compares three classification algorithms on the Iris dataset:

- **K-Nearest Neighbors (KNN)**
- **Support Vector Machine (SVM)** — linear, polynomial, and RBF kernels
- **Random Forest** — the focus algorithm, explored in depth conceptually

The goal is not just to report accuracy numbers, but to build intuition for *why* different algorithms behave the way they do on the same data, and when each one is the right tool for the job.

## 📊 Dataset

The [Iris dataset](https://archive.ics.uci.edu/dataset/53/iris) contains 150 samples across three species:

- *Iris-setosa*
- *Iris-versicolor*
- *Iris-virginica*

Each sample has four numeric features (in cm): `SepalLengthCm`, `SepalWidthCm`, `PetalLengthCm`, `PetalWidthCm`. The dataset is perfectly balanced with 50 samples per class and contains no missing values.

## ⚙️ Methodology

1. **Preprocessing**
   - No missing values to handle.
   - Features scaled using `StandardScaler` (applied for KNN and SVM; not needed for Random Forest).
   - 80/20 train-test split, stratified to preserve class balance (`random_state=42`).

2. **Models trained**
   - `KNeighborsClassifier` (default `n_neighbors=5`)
   - `SVC` with `kernel='linear'`, `kernel='poly'` (degree=3), and `kernel='rbf'`
   - `RandomForestClassifier` (default `n_estimators=100`, `random_state=42`)

3. **Evaluation**
   - Accuracy score
   - Confusion matrix

## 📈 Results

| Model            | Accuracy |
|-------------------|----------|
| KNN (k=5)          | 0.9333   |
| SVM (linear)       | 1.0000   |
| SVM (poly, deg=3)  | 0.9000   |
| SVM (RBF)          | 0.9667   |
| Random Forest      | 0.9000   |

On this train/test split, the **linear SVM achieved perfect accuracy**, while the other models each made a small number of misclassifications, generally confusing *Versicolor* and *Virginica* samples — the two species with the most overlapping feature distributions.

## 🌲 Understanding Random Forest

Random Forest is an ensemble method that combines many decision trees to produce a more accurate and robust classifier. It works by:

- **Bootstrap Aggregating (Bagging):** each tree trains on a random sample (with replacement) of the training data.
- **Random Feature Selection:** each split considers only a random subset of features (typically √n_features for classification).
- **Tree Growing:** trees grow to full depth without pruning.
- **Voting:** the final prediction is the majority vote across all trees.

**Strengths:** strong out-of-the-box accuracy, resistant to overfitting through averaging, handles non-linear relationships, provides feature importance, needs no feature scaling.

**Limitations:** less interpretable than a single tree, more computationally expensive, can still overfit noisy data, and tends to underperform linear models on very high-dimensional sparse data (e.g. text).

**Best suited for:** mixed feature types, non-linear relationships, noisy/outlier-prone data, and medium-sized datasets where interpretability isn't the top priority.

**Less suited for:** cases requiring a fully transparent model, tightly constrained training time/memory, or extremely high-dimensional sparse data.

## 🎓 Key Takeaways

- Feature scaling matters for distance-based algorithms (KNN, SVM) but not for tree-based ones.
- Different algorithms can reach similar accuracy on simple, well-separated datasets like Iris, even though their internal decision processes are very different.
- Confusion matrices reveal *which* classes are being confused, not just an aggregate accuracy score — useful for spotting borderline or outlier samples.

## 🗂️ Repository Structure

```
.
├── Exploring_a_New_Classification_Algorithm.ipynb   # Main notebook: data loading, models, evaluation
├── Iris.csv                                          # Dataset (not included — see Setup)
└── README.md                                         # Project documentation
```

## 🚀 Setup & Usage

1. Clone the repository:
   ```bash
   git clone <your-repo-url>
   cd <your-repo-name>
   ```

2. Install dependencies:
   ```bash
   pip install pandas numpy scikit-learn dataframe_image
   ```

3. Download the [Iris dataset](https://www.kaggle.com/datasets/uciml/iris) and place `Iris.csv` in the project directory (or update the file path in the notebook).

4. Run the notebook:
   ```bash
   jupyter notebook Exploring_a_New_Classification_Algorithm.ipynb
   ```

## 🛠️ Built With

- [Python 3](https://www.python.org/)
- [pandas](https://pandas.pydata.org/) & [NumPy](https://numpy.org/)
- [scikit-learn](https://scikit-learn.org/)
- [Jupyter](https://jupyter.org/) / Google Colab

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

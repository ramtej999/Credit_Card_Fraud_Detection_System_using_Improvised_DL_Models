# Credit Card Fraud Detection Using Deep Learning

## 📌 Project Overview

Credit card fraud detection is an important application of machine learning and deep learning in financial security. The objective of this project is to identify fraudulent credit card transactions from highly imbalanced transaction data.

This project implements and compares five deep learning architectures:

1. Convolutional Neural Network (CNN)
2. Long Short-Term Memory (LSTM)
3. Autoencoder
4. FT-Transformer
5. TabNet

The models are evaluated using multiple classification metrics to understand their ability to detect fraudulent transactions while minimizing false positives.

## 🎯 Objectives

- Develop deep learning models for credit card fraud detection.
- Handle the highly imbalanced nature of transaction data.
- Compare CNN, LSTM, Autoencoder, FT-Transformer, and TabNet.
- Optimize selected model hyperparameters using Optuna.
- Evaluate model performance using classification and anomaly detection metrics.
- Identify the most effective architecture for detecting fraudulent transactions.

## 📊 Dataset

**Dataset:** [Credit Card Fraud Detection – Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

The dataset contains transactions made by European cardholders in September 2013.

| Attribute | Description |
|---|---|
| Total Transactions | 284,807 |
| Genuine Transactions | 284,315 |
| Fraudulent Transactions | 492 |
| Input Features | 30 |
| Target Variable | Class |

- `Class = 0`: Genuine transaction
- `Class = 1`: Fraudulent transaction

The dataset is highly imbalanced, with fraudulent transactions representing approximately 0.173% of all transactions.

## 🏗️ Models Implemented

### 1. Convolutional Neural Network (CNN)

A 1D CNN is used to extract local patterns from the transaction feature representation. Convolution and pooling layers learn useful feature combinations for fraud classification.

### 2. Long Short-Term Memory (LSTM)

An LSTM network processes the transaction features as a pseudo-sequence and learns relationships between feature positions using its internal memory mechanisms.

### 3. Autoencoder

An Autoencoder is trained using only genuine transactions. It learns to reconstruct normal transaction patterns. Transactions with high reconstruction errors are treated as potential anomalies.

### 4. FT-Transformer

FT-Transformer uses feature tokenization and Transformer encoder layers to learn relationships between numerical tabular features. Optuna is used for hyperparameter optimization.

### 5. TabNet

TabNet is an attention-based deep learning architecture designed for tabular data. It uses sequential attention to select relevant features during prediction. Its hyperparameters are optimized using Optuna.

**Note:** CNN and LSTM process the tabular features as feature-index sequences; they do not use actual chronological transaction histories.

## ⚙️ Methodology

The project follows these major stages:

1. Dataset loading and inspection.
2. Data preprocessing and feature scaling.
3. Stratified train-validation-test splitting.
4. Handling class imbalance where applicable.
5. Model architecture implementation.
6. Model training and validation.
7. Hyperparameter optimization using Optuna for FT-Transformer and TabNet.
8. Validation-based threshold selection.
9. Final testing and performance comparison.
10. Visualization of evaluation results.

### Data Splitting

The dataset is divided using stratified sampling:

- Training: 60%
- Validation: 20%
- Testing: 20%

The `StandardScaler` is fitted on the training data and applied to validation and test data to prevent data leakage.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras, PyTorch |
| Tabular Deep Learning | PyTorch TabNet |
| Hyperparameter Optimization | Optuna |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Development Environment | Google Colab / Jupyter Notebook |

## 📈 Evaluation Metrics

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Specificity
- ROC-AUC
- PR-AUC
- Matthews Correlation Coefficient (MCC)
- Confusion Matrix

For highly imbalanced fraud detection datasets, Precision, Recall, F1-Score, and PR-AUC provide important insights beyond accuracy.

## 🏆 Results and Model Comparison

The following results were obtained on the test dataset:

| Model | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| FT-Transformer | 0.8791 | 0.8081 | **0.8421** | **0.9732** | **0.8012** |
| CNN | 0.7379 | 0.7677 | 0.7525 | 0.9528 | 0.6910 |
| TabNet | 0.7172 | 0.7172 | 0.7172 | 0.9678 | 0.6495 |
| LSTM | 0.8022 | 0.7374 | 0.7684 | 0.9483 | 0.6423 |
| Autoencoder | 0.5172 | 0.4545 | 0.4839 | 0.9629 | 0.5322 |

### Key Findings

- FT-Transformer achieved the best overall performance.
- It obtained an F1-score of 0.8421 and PR-AUC of 0.8012.
- CNN achieved the second-highest PR-AUC among the five models.
- TabNet demonstrated strong ROC-AUC performance.
- The Autoencoder provided an unsupervised anomaly detection approach.

## 📁 Project Structure

```text
Credit-Card-Fraud-Detection/
│
├── Credit_Card_Fraud_Detection_Commented_Important_Sections.ipynb
│
├── README.md
│
├── report/
│   └── Project_Report.pdf
│
├── presentation/
│   └── Project_Presentation.pptx
│
└── results/
    ├── confusion_matrices.png
    ├── roc_curve.png
    └── precision_recall_curve.png
```

*The folder structure above is a suggested organization. Include only files that are actually present in your repository.*

## 🚀 How to Run the Project

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Credit-Card-Fraud-Detection
```

### 2. Install Dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow torch optuna pytorch-tabnet
```

### 3. Download the Dataset

Download `creditcard.csv` from the Kaggle dataset link provided above.

Place it in the location expected by the notebook.

### 4. Run the Notebook

Open the Jupyter Notebook or upload it to Google Colab.

Run the cells sequentially to execute preprocessing, model training, evaluation, and comparison.

**Note:** Training time depends on the available hardware and runtime configuration.

## 🔮 Future Enhancements

- Evaluate the models on larger and more diverse transaction datasets.
- Explore ensemble and hybrid deep learning architectures.
- Improve fraud detection using real-time transaction streams.
- Investigate explainable AI techniques for model interpretability.
- Optimize models for deployment in production environments.

## 👨‍💻 Project Information

**Project Title:** Credit Card Fraud Detection Using Five Deep Learning Models

**Domain:** Deep Learning | Financial Fraud Detection

**Models:** CNN, LSTM, Autoencoder, FT-Transformer, TabNet


---

*This project was developed for academic and research purposes to study and compare deep learning approaches for detecting fraudulent credit card transactions.*

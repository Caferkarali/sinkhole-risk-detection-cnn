# 🕳️ Sinkhole (Obruk) Risk Detection via Pseudo-Labeling

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![Scikit-Learn](https://img.shields.io/badge/Library-Scikit--Learn-blue)

## 📌 Project Overview
This project implements a **Semi-Supervised Learning** pipeline to detect geological anomalies, specifically Sinkholes (*Obruk*).

In scenarios where labeled data is scarce or unavailable, this project utilizes **Transfer Learning** and **Clustering** to generate pseudo-labels for the dataset. A Convolutional Neural Network (CNN) is then trained on these generated labels to classify images into "High Risk" (Sinkhole) and "Low Risk" (Non-Sinkhole) categories.

## 🧠 Methodology

The pipeline consists of four main stages:

1.  **Feature Extraction (VGG16):**
    * Uses a pre-trained **VGG16** model (weights from ImageNet) without the top layers.
    * Extracts deep feature representations from the raw geological images.

2.  **Data Augmentation:**
    * Increases the dataset size by generating 5 augmented versions of each image (rotation, shift, shear, zoom) to improve model robustness.

3.  **Pseudo-Labeling (KMeans):**
    * Applies **KMeans Clustering** (k=2) to the extracted VGG16 features.
    * Clusters the data into two groups, effectively assigning "0" and "1" labels to the previously unlabeled data.

4.  **Classification (Custom CNN):**
    * Trains a fully connected Neural Network (Dense layers with Dropout) on the features and the pseudo-labels.
    * Uses `EarlyStopping` to prevent overfitting.

## 📊 Evaluation Metrics
The model is evaluated using comprehensive metrics to ensure reliability:
* **F1-Score & Accuracy:** For overall performance.
* **ROC-AUC Score:** To measure the model's ability to distinguish between classes.
* **Confusion Matrix:** To visualize True Positives and False Negatives.
* **Precision & Recall:** Critical for risk assessment tasks.

## 🛠 Installation & Usage

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/](https://github.com/)[YOUR_USERNAME]/sinkhole-risk-detection-cnn.git
    cd sinkhole-risk-detection-cnn
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Prepare Data:**
    Place your image files (`.jpg`, `.png`) inside a folder named `images/`.

4.  **Run the analysis:**
    ```bash
    python main.py
    ```

## 📈 Visualizations
The script automatically generates the following plots:
* **Confusion Matrix Heatmap:** Visualizes misclassifications.
* **ROC Curve:** Shows the trade-off between sensitivity and specificity.
* **Risk Score Distribution:** Histogram of predicted probabilities.
* **Performance Bar Chart:** Summary of accuracy.

## 📄 Output
A detailed report is saved to `detailed_results_report.txt` containing all numerical metrics and the confusion matrix.

## 🤝 Contribution
Contributions to improve the clustering logic or the classifier architecture are welcome.

## 📝 License
This project is open-source and available under the MIT License.

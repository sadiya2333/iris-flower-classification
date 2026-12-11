# 🌸 Iris Flower Classification

A machine learning project that classifies iris flowers into three species (**setosa**, **versicolor**, **virginica**) from four flower measurements, built with Python and scikit-learn.

## 📌 Objective

- Use flower measurements as input data
- Train classification models to predict the species
- Evaluate accuracy and performance on unseen test data
- Learn the basic concepts of classification in machine learning

## 📂 Dataset

The classic Iris dataset: 150 flowers, 50 per species.

| Feature | Description |
|---|---|
| SepalLengthCm | Sepal length in cm |
| SepalWidthCm | Sepal width in cm |
| PetalLengthCm | Petal length in cm |
| PetalWidthCm | Petal width in cm |
| Species | Target: setosa, versicolor or virginica |

## 🛠️ Tech Stack

- Python 3
- pandas, NumPy
- Matplotlib, Seaborn
- scikit-learn
- VS Code, Git, GitHub

## 🔄 Project Workflow

1. **Load and clean the data:** check for missing values and duplicates, and remove the `Id` column
2. **Exploratory data analysis:** pairplot, correlation heatmap and boxplots
3. **Preprocessing:** label encoding of species, 80/20 stratified train/test split, feature scaling
4. **Model training:** Logistic Regression, KNN, Decision Tree, Random Forest and SVM compared with 5-fold cross-validation
5. **Hyperparameter tuning:** GridSearchCV on the best model
6. **Evaluation:** accuracy, classification report and confusion matrix on the test set

## 📊 Exploratory Analysis

![Pairplot](images/pairplot.png)

- Setosa is clearly separated from the other two species.
- Petal length and petal width separate the species best.
- Versicolor and virginica overlap in the sepal measurements, which is where most errors occur.

![Correlation Heatmap](images/correlation_heatmap.png)

## 🤖 Model Comparison

![Model Comparison](images/model_comparison.png)

| Model | Test Accuracy |
|---|---|
| Logistic Regression | XX% |
| KNN | XX% |
| Decision Tree | XX% |
| Random Forest | XX% |
| SVM | XX% |

*(Replace XX with the values printed in your output.)*

## ✅ Final Results

- **Best model:** SVM (tuned)  <!-- change if another model won -->
- **Best parameters:** `{'C': ..., 'gamma': ..., 'kernel': ...}`
- **Test accuracy:** XX%

![Confusion Matrix](images/confusion_matrix.png)

The confusion matrix shows that setosa is always classified correctly, and the few mistakes (if any) are between versicolor and virginica.

![Feature Importance](images/feature_importance.png)

## 💡 Key Learnings

- How to split data into training and test sets, and why stratification matters
- Why feature scaling is done inside a pipeline to avoid data leakage
- Comparing models fairly with cross-validation instead of a single split
- Reading a confusion matrix and a classification report (precision, recall, F1-score)
- Tuning hyperparameters with GridSearchCV

## 🚀 How to Run

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/iris-flower-classification.git
cd iris-flower-classification

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the project
python src/iris_classification.py
```

Charts are saved to `images/` and the trained model to `models/`.

## 📁 Project Structure

```
iris-flower-classification/
├── data/
│   └── iris.csv
├── images/               # saved charts
├── models/               # saved model
├── notebooks/
├── src/
│   └── iris_classification.py
├── README.md
├── requirements.txt
└── .gitignore
```

## 👩‍💻 Author

**Sadiya Shakil Sayyad**
GitHub: [sadiya2333]
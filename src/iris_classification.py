from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

sns.set_theme(style="whitegrid")
RANDOM_STATE = 42
Path("images").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)

# %% 2. Load the dataset
# Tries your CSV first; falls back to scikit-learn's built-in Iris data.
csv_candidates = [Path("data/iris.csv")]
csv_path = next((p for p in csv_candidates if p.exists()), None)

if csv_path is not None:
    df = pd.read_csv(csv_path)
    print(f"Loaded your dataset: {csv_path}")
else:
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    df["species"] = df["target"].map(dict(enumerate(iris.target_names)))
    df = df.drop(columns="target")
    df.columns = ["sepal_length", "sepal_width", "petal_length",
                  "petal_width", "species"]
    print("CSV not found, using scikit-learn's built-in Iris dataset.")

# %% 3. Clean column names and detect the target column
# Drop an ID column if present (e.g. Kaggle's Iris.csv has "Id")
df = df.drop(columns=[c for c in df.columns if c.strip().lower() == "id"],
             errors="ignore")

# Target = a column named species/class/variety/target, else the last column
target_names_options = ["species", "class", "variety", "target", "label"]
target_col = next((c for c in df.columns if c.strip().lower() in target_names_options),
                  df.columns[-1])
feature_cols = [c for c in df.columns if c != target_col]

# Remove "Iris-" prefix if present (Iris-setosa -> setosa)
df[target_col] = df[target_col].astype(str).str.replace("Iris-", "", regex=False)

print("Target column  :", target_col)
print("Feature columns:", feature_cols)
df.head()

# %% 4. Explore the data
print("Shape:", df.shape)
print("\nInfo:")
df.info()
print("\nSummary statistics:")
print(df.describe().round(2))
print("\nMissing values:\n", df.isnull().sum())
print("\nDuplicate rows:", df.duplicated().sum())
print("\nClass distribution:\n", df[target_col].value_counts())

# %% 5. Clean the data
df = df.drop_duplicates().dropna().reset_index(drop=True)
print("Shape after cleaning:", df.shape)

# %% 6. Visualize
# 6a. Pairplot: how well do the features separate the species?
pair = sns.pairplot(df, hue=target_col, diag_kind="hist")
pair.savefig("images/pairplot.png", dpi=120)
plt.show()

# 6b. Correlation heatmap
plt.figure(figsize=(6, 5))
sns.heatmap(df[feature_cols].corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature Correlation")
plt.tight_layout()
plt.savefig("images/correlation_heatmap.png", dpi=120)
plt.show()

# 6c. Boxplots of each feature per species
fig, axes = plt.subplots(1, len(feature_cols), figsize=(4 * len(feature_cols), 4))
for ax, col in zip(axes, feature_cols):
    sns.boxplot(data=df, x=target_col, y=col, ax=ax)
    ax.set_title(col)
    ax.set_xlabel("")
plt.tight_layout()
plt.savefig("images/boxplots.png", dpi=120)
plt.show()

# %% 7. Prepare features (X) and labels (y)
X = df[feature_cols]
encoder = LabelEncoder()
y = encoder.fit_transform(df[target_col])
class_names = encoder.classes_
print("Classes:", dict(enumerate(class_names)))

# %% 8. Train / test split (80% / 20%, stratified keeps class balance)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)
print("Train size:", X_train.shape[0], "| Test size:", X_test.shape[0])

# %% 9. Compare several models with 5-fold cross-validation
# A Pipeline scales the data inside each fold (avoids data leakage).
models = {
    "Logistic Regression": LogisticRegression(max_iter=500),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(random_state=RANDOM_STATE),
    "SVM": SVC(random_state=RANDOM_STATE),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_results = []
for name, model in models.items():
    pipe = Pipeline([("scaler", StandardScaler()), ("model", model)])
    scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
    cv_results.append({"Model": name,
                       "CV Mean Accuracy": scores.mean(),
                       "CV Std": scores.std()})

cv_df = (pd.DataFrame(cv_results)
         .sort_values("CV Mean Accuracy", ascending=False)
         .reset_index(drop=True))
print(cv_df.round(4))

# %% 10. Test-set accuracy for every model
test_results = []
fitted = {}
for name, model in models.items():
    pipe = Pipeline([("scaler", StandardScaler()), ("model", model)])
    pipe.fit(X_train, y_train)
    fitted[name] = pipe
    test_results.append({"Model": name,
                         "Test Accuracy": accuracy_score(y_test, pipe.predict(X_test))})

test_df = (pd.DataFrame(test_results)
           .sort_values("Test Accuracy", ascending=False)
           .reset_index(drop=True))
print(test_df.round(4))

plt.figure(figsize=(7, 4))
sns.barplot(data=test_df, x="Test Accuracy", y="Model", palette="viridis")
plt.xlim(0.8, 1.02)
plt.title("Model Comparison (Test Accuracy)")
plt.tight_layout()
plt.savefig("images/model_comparison.png", dpi=120)
plt.show()

# %% 11. Hyperparameter tuning on the best candidate (SVM shown here)
param_grid = {
    "model__C": [0.1, 1, 10, 100],
    "model__kernel": ["linear", "rbf"],
    "model__gamma": ["scale", 0.1, 0.01],
}
pipe = Pipeline([("scaler", StandardScaler()),
                 ("model", SVC(random_state=RANDOM_STATE))])
grid = GridSearchCV(pipe, param_grid, cv=cv, scoring="accuracy", n_jobs=-1)
grid.fit(X_train, y_train)

print("Best parameters :", grid.best_params_)
print("Best CV accuracy:", round(grid.best_score_, 4))
best_model = grid.best_estimator_

# %% 12. Final evaluation on the unseen test set
y_pred = best_model.predict(X_test)

print("Test Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, target_names=class_names))

# %% 13. Confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("images/confusion_matrix.png", dpi=120)
plt.show()

# %% 14. Feature importance (from a Random Forest)
rf = RandomForestClassifier(random_state=RANDOM_STATE).fit(X_train, y_train)
importances = (pd.Series(rf.feature_importances_, index=feature_cols)
               .sort_values(ascending=True))
importances.plot(kind="barh", figsize=(6, 4), title="Feature Importance")
plt.tight_layout()
plt.savefig("images/feature_importance.png", dpi=120)
plt.show()

# %% 15. Save the model
joblib.dump({"model": best_model, "classes": class_names,
             "features": feature_cols}, "models/iris_model.joblib")
print("Model saved to models/iris_model.joblib")

# %% 16. Predict a new flower
# Order of values must match feature_cols printed in cell 3
new_flower = pd.DataFrame([[5.1, 3.5, 1.4, 0.2]], columns=feature_cols)
pred = best_model.predict(new_flower)[0]
print("Predicted species:", class_names[pred])
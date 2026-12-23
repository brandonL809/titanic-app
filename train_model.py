"""Train, evaluate and save the Titanic survival model (run once: python train_model.py)."""
import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).parent
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)

df = pd.read_csv(ROOT / "data" / "train.csv")

FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
X = df[FEATURES].copy()
y = df["Survived"]                                   # target: 0 = died, 1 = survived

X["Embarked"] = X["Embarked"].fillna(X["Embarked"].mode()[0])
X = pd.get_dummies(X, columns=["Sex", "Embarked"], dtype=int)

# stratified split: same share of survivors in train and test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# missing Age: fill with the median of the training set only
age_median = X_train["Age"].median()
X_train = X_train.fillna({"Age": age_median})
X_test = X_test.fillna({"Age": age_median})

clf = RandomForestClassifier(random_state=42)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("accuracy:", round(accuracy, 3))
print(confusion_matrix(y_test, y_pred))              # rows = true, columns = predicted
print(classification_report(y_test, y_pred))

joblib.dump(clf, MODELS / "titanic.joblib")
info = {"sklearn_version": sklearn.__version__, "accuracy": round(accuracy, 4)}
(MODELS / "model_info.json").write_text(json.dumps(info, indent=2))
print("saved models/titanic.joblib")

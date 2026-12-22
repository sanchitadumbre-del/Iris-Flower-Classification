# Iris Flower Classification Project

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

# Load Dataset
iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df["species"] = iris.target

# Display Dataset
print("First Five Rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())

# Visualization
sns.pairplot(df, hue="species")
plt.show()

# Features and Target
X = df.drop("species", axis=1)
y = df["species"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Logistic Regression Model
model1 = LogisticRegression(max_iter=200)
model1.fit(X_train, y_train)

pred1 = model1.predict(X_test)

print("\nLogistic Regression Accuracy:")
print(accuracy_score(y_test, pred1))

# KNN Model
model2 = KNeighborsClassifier(n_neighbors=5)
model2.fit(X_train, y_train)

pred2 = model2.predict(X_test)

print("\nKNN Accuracy:")
print(accuracy_score(y_test, pred2))

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, pred2))

# Confusion Matrix
cm = confusion_matrix(y_test, pred2)

sns.heatmap(cm, annot=True, cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

print("\nIris Flower Classification Completed!")
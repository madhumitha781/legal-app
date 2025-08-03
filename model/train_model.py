import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
import pickle
import os

# Load and preprocess dataset
df = pd.read_csv("combined.csv").dropna(subset=["description"])
labels = pd.factorize(df["title"])[0]  # Turn titles into numeric classes

X_train, X_test, y_train, y_test = train_test_split(df["description"], labels, test_size=0.2, random_state=42)

# Train SVM with TF-IDF
model = make_pipeline(TfidfVectorizer(), SVC(probability=True, kernel="linear"))
model.fit(X_train, y_train)

# Save model
os.makedirs("model", exist_ok=True)
with open("model/model.pkl", "wb") as f:
    pickle.dump(model, f)

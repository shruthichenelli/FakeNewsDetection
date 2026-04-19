import pandas as pd
import nltk
import string
import pickle
from nltk.corpus import stopwords 
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
nltk.download('stopwords') 
stop_words = set(stopwords.words('english'))
# Load dataset
fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")
# Add labels
fake["label"] = 0
true["label"] = 1
data = pd.concat([fake, true], axis=0).sample(frac=1).reset_index(drop=True)
data = data[["text", "label"]]
def clean_text(text):
    text = str(text).lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)
data["text"] = data["text"].apply(clean_text)
X = data["text"]
y = data["label"]
# TF-IDF (Statistical feature extraction)
vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1,2))
X_vec = vectorizer.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.2, random_state=42)
# Model 1: Logistic Regression
model_lr = LogisticRegression(max_iter=1000)
model_lr.fit(X_train, y_train)
# Model 2: Naive Bayes
model_nb = MultinomialNB()
model_nb.fit(X_train, y_train)
# Evaluation function
def evaluate(model):
    pred = model.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred)
    }
print("Logistic Regression:", evaluate(model_lr))
print("Naive Bayes:", evaluate(model_nb))
# Save models
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))
pickle.dump(model_lr, open("model_lr.pkl", "wb"))
pickle.dump(model_nb, open("model_nb.pkl", "wb"))

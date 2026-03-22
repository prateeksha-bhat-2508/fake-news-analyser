import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import pickle
import seaborn as sns
import matplotlib.pyplot as plt
import os

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc

# Load datasets
fake = pd.read_csv('Fake.csv')
true = pd.read_csv('True.csv')

# Labels
fake['label'] = 0
true['label'] = 1

# Combine + shuffle
df = pd.concat([fake, true])
df = df.sample(frac=1).reset_index(drop=True)

# Use full text
X = df['text'].astype(str)
y = df['label']

# Vectorization
vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
X_vec = vectorizer.fit_transform(X)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X_vec, y, test_size=0.2, random_state=42
)

# Model
model = MultinomialNB()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:,1]

# Metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

# Create static folder
os.makedirs("static", exist_ok=True)

# 🔴 CONFUSION MATRIX
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(4,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Reds',
            xticklabels=['Fake','Real'],
            yticklabels=['Fake','Real'])

plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')

plt.savefig("static/confusion_matrix.png")
plt.close()

# 🔴 ROC CURVE
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0,1], [0,1], linestyle='--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()

plt.savefig("static/roc_curve.png")
plt.close()

# 🔴 METRICS BAR GRAPH (THIS WAS MISSING)
metrics_values = [accuracy, precision, recall, f1]

plt.figure()
plt.bar(['Accuracy','Precision','Recall','F1'], metrics_values, color='red')
plt.title("Model Performance Metrics")
plt.ylim(0,1)

plt.savefig("static/metrics_bar.png")
plt.close()

# Save metrics
with open("model/metrics.pkl", "wb") as f:
    pickle.dump({
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": roc_auc
    }, f)

# Save model + vectorizer
pickle.dump(model, open('model/model.pkl', 'wb'))
pickle.dump(vectorizer, open('model/vectorizer.pkl', 'wb'))

print("Model trained successfully!")
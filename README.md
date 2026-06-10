# 📰 Fake News Analyzer

A full-stack web application that detects whether a news article is **Real or Fake** using Machine Learning and Natural Language Processing (NLP).

---

## 🚀 Features

- 🔐 User Authentication (Login/Register)
- 🧠 Fake vs Real News Detection (ML Model)
- 📊 Confidence Score & Visualization
- 🧾 News Summary
- 🧠 Sentiment Analysis (NLP)
- 🏷️ Category Classification (Politics, Sports, Movies, etc.)
- 📉 Confusion Matrix & ROC Curve
- 📊 Performance Metrics (Accuracy, Precision, Recall, F1 Score)
- 📈 Graphs using Chart.js + Matplotlib
- 🗄️ MongoDB Database (stores users & history)
- 🔗 Trusted source links

---

## 🧠 Machine Learning

- Model: **Multinomial Naive Bayes**
- Feature Extraction: **TF-IDF Vectorization**
- Dataset: **Kaggle Fake & Real News Dataset**
- Evaluation Metrics:
  - Accuracy
  - Precision
  - Recall
  - F1 Score
  - ROC-AUC Curve

---

## 🛠️ Tech Stack

### Frontend
- HTML
- CSS (Custom UI - Dark Theme)
- JavaScript
- Chart.js
- REST API Integration

### Backend
- Flask (Python)

### Database
- MongoDB

### ML & NLP
- Scikit-learn
- NLTK
- Matplotlib
- Seaborn

---

## 📁 Project Structure

```text
fake-news-app/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── model/
│   ├── model.pkl
│   ├── vectorizer.pkl
│   └── metrics.pkl
├── data/
│   ├── Fake.csv
│   └── True.csv
├── templates/
│   ├── login.html
│   ├── register.html
│   └── dashboard.html
├── static/
│   ├── style.css
│   └── screenshots/
├── results/
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── metrics_bar.png
```
## ⚙️ How to Run

### 1. Install dependencies

pip install flask pymongo scikit-learn nltk matplotlib seaborn


### 2. Train model

python train_model.py


### 3. Run app

python app.py


---

## Screenshots

### Login Page
![Login Page](SS/loginpage.png)

### Results Page 1
![News Page 1](SS/newsSS1.png)

### Results Page 2
![News Page 2](SS/newsSS2.png)

## 📊 Model Evaluation

The model performance is evaluated using:
- Confusion Matrix
- ROC Curve
- Metrics Visualization Graph

---

## 🎯 Future Improvements

- Use Deep Learning models (LSTM/BERT)
- Add live news API integration
- Improve dataset diversity

---

## 👩‍💻 Author

Developed as a Full Stack + Machine Learning project.
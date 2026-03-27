from flask import Flask, render_template, request, redirect, session
from pymongo import MongoClient
import pickle
import random
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

nltk.download('vader_lexicon')
sia = SentimentIntensityAnalyzer()

app = Flask(__name__)
app.secret_key = "secret123"

# MongoDB
client = MongoClient("mongodb://localhost:27017/")
db = client["fake_news_db"]
users = db["users"]
history = db["history"]

# Load ML model
model = pickle.load(open('model/model.pkl', 'rb'))
vectorizer = pickle.load(open('model/vectorizer.pkl', 'rb'))
metrics = pickle.load(open('model/metrics.pkl', 'rb'))

# Fake explanations
def generate_fake_explanation():
    reasons = [
        "Unverified source",
        "Clickbait headline",
        "Lack of credible references",
        "Highly emotional language",
        "No supporting evidence"
    ]
    return random.sample(reasons, 2)

# Trusted sources
def generate_sources(category):
    sources_map = {
        "Politics": [
            ("BBC Politics", "https://www.bbc.com/news/politics"),
            ("Reuters Politics", "https://www.reuters.com/world/"),
        ],
        "Health": [
            ("WHO", "https://www.who.int"),
            ("CDC", "https://www.cdc.gov"),
        ],
        "Sports": [
            ("ESPN", "https://www.espn.com"),
            ("BBC Sport", "https://www.bbc.com/sport"),
        ],
        "Movies": [
            ("IMDb News", "https://www.imdb.com/news/"),
            ("Variety", "https://variety.com"),
        ],
        "Finance": [
            ("Bloomberg", "https://www.bloomberg.com"),
            ("Economic Times", "https://economictimes.indiatimes.com"),
        ],
        "General": [
            ("BBC", "https://www.bbc.com"),
            ("Reuters", "https://www.reuters.com"),
        ]
    }
    return sources_map.get(category, sources_map["General"])

@app.route('/')
def home():
    return redirect('/login')

@app.route('/register', methods=['GET','POST'])
def register():
    if request.method == 'POST':
        users.insert_one({
            "username": request.form['username'],
            "password": request.form['password']
        })
        return redirect('/login')
    return render_template('register.html')

@app.route('/login', methods=['GET','POST'])
def login():
    if request.method == 'POST':
        user = users.find_one({
            "username": request.form['username'],
            "password": request.form['password']
        })
        if user:
            session['user'] = user['username']
            return redirect('/dashboard')
        return "Invalid Credentials"
    return render_template('login.html')

@app.route('/dashboard', methods=['GET','POST'])
def dashboard():
    if 'user' not in session:
        return redirect('/login')

    result = None
    confidence = None
    reasons = []
    sources = []
    category = None
    good = []
    bad = []
    top_words= []
    sentiment = {'pos': 0, 'neu': 0, 'neg': 0, 'compound': 0}
    text= ""
    summary= ""

    if request.method == 'POST':
        text = request.form['news']
        summary = text[:200] + "..." if len(text) > 200 else text

        # ML Prediction
        vec = vectorizer.transform([text])
        pred = model.predict(vec)[0]
        prob = model.predict_proba(vec)[0]
        # Get important words
        feature_names = vectorizer.get_feature_names_out()
        top_indices = vec.toarray()[0].argsort()[-5:]
        top_words = [feature_names[i] for i in top_indices]
        confidence = round(max(prob) * 100, 2)
        result = "Real News ✅" if pred == 1 else "Fake News ❌"

        # Sentiment Analysis
        sentiment = sia.polarity_scores(text)

        # Categorization
        text_lower = text.lower()

        if any(word in text_lower for word in ["election", "minister", "government", "policy"]):
            category = "Politics"

        elif any(word in text_lower for word in ["covid", "hospital", "doctor", "health"]):
            category = "Health"

        elif any(word in text_lower for word in ["stock", "market", "economy", "finance"]):
            category = "Finance"

        elif any(word in text_lower for word in ["movie", "film", "actor", "cinema"]):
            category = "Movies"

        elif any(word in text_lower for word in ["cricket", "football", "match", "tournament"]):
            category = "Sports"

        elif any(word in text_lower for word in ["india", "national"]):
            category = "National News"

        elif any(word in text_lower for word in ["world", "international", "global"]):
            category = "International News"

        else:
            category = "General"

        # Trust / Untrust signals
        # Stronger analysis
    if sentiment['compound'] > 0.2:
        good.append("Language tone is neutral or informative")

    if sentiment['compound'] < -0.6:
        bad.append("Highly emotional or sensational tone detected")

    if len(text.split()) > 100:
        good.append("Article length suggests detailed reporting")

    if len(text.split()) < 25:
        bad.append("Content is too short to verify authenticity")

    if any(word in text.lower() for word in ["according", "report", "official"]):
        good.append("Contains reporting-style language")

    if any(word in text.lower() for word in ["shocking", "viral", "breaking", "alert"]):
        bad.append("Contains clickbait or exaggerated keywords")

    if any(char.isdigit() for char in text):
        good.append("Includes numerical/statistical references")

    if text.count('!') > 1:
        bad.append("Excessive punctuation indicates sensationalism")
            # Extra info
        reasons = generate_fake_explanation()
        sources = generate_sources(category)

        # Save to DB
        history.insert_one({
            "user": session['user'],
            "text": text,
            "result": result,
            "confidence": confidence,
            "category": category,
           
        })

    return render_template(
        'dashboard.html',
        result=result,
        confidence=confidence,
        reasons=reasons,
        sources=sources,
        category=category,
        good=good,
        bad=bad,
        top_words=top_words,
        summary=summary,
        sentiment=sentiment,
        metrics=metrics
    )

@app.route('/logout')

@app.route('/api/analyze', methods=['POST'])
def api_analyze():
    data = request.get_json(silent=True) or {}
    text = data.get("news", "")

    if not text.strip():
        return {"error": "No text provided"}, 400

    # ML prediction
    vec = vectorizer.transform([text])
    pred = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0]

    confidence = round(max(prob) * 100, 2)
    result = "Real News" if pred == 1 else "Fake News"

    return {
        "result": result,
        "confidence": confidence
    }
def logout():
    session.pop('user', None)
    return redirect('/login')

if __name__ == "__main__":
    app.run(debug=True)
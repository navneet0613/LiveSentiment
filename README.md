# Real-Time Social Media Sentiment Analysis Using TF-IDF and Logistic Regression

This project implements a real-time sentiment analysis system for short social media text (e.g., tweets) using TF-IDF features and a multinomial Logistic Regression model, deployed as an interactive Streamlit web app. It was developed as part of the ELC Real-Time Data Analysis activity.

## 1. Dataset

- **Primary dataset:** Twitter US Airline Sentiment (Kaggle)  
- **Optional augmentation:** Sentiment140 dataset (Twitter polarity)  
- **Modality:** Textual data (tweets and short messages)  
- **Labels:** Negative, Neutral, Positive (mapped to 0, 1, 2)

Basic exploratory analysis includes:
- Number of samples and per-class distribution
- Example tweets for each sentiment
- Simple statistics such as text length distribution and common tokens

## 2. Preprocessing

Text preprocessing is applied consistently during training and inference using a shared function:

- Lowercasing all text  
- Removing URLs, user mentions, and hashtags  
- Removing non-alphabetic characters (keeping spaces and simple emoticons like `:)`)  
- Collapsing extra spaces  
- Converting cleaned text into TF-IDF vectors with:
  - `max_features = 12000`
  - `ngram_range = (1, 2)` (unigrams + bigrams)
  - `min_df = 3`, `max_df = 0.9`

## 3. Model

A multinomial Logistic Regression classifier is trained on TF-IDF features:

- Algorithm: Logistic Regression (scikit-learn)
- Settings:
  - `max_iter = 400`
  - `class_weight = "balanced"`
  - `n_jobs = -1`
- Target classes:
  - `0` → Negative  
  - `1` → Neutral  
  - `2` → Positive  

The final trained artifacts are stored as:

- `model.pkl` – serialized Logistic Regression model  
- `vectorizer.pkl` – serialized TF-IDF vectorizer  

## 4. Model Evaluation

The model is evaluated on a held-out test split using:

- Accuracy  
- Precision, Recall, F1-score (weighted)  
- Full classification report per class (negative, neutral, positive)  
- Confusion matrix

These metrics are suitable for the ELC **Model Evaluation & Performance Analysis** module and can be presented as plots (train vs validation) and tables.

## 5. Deployment (Streamlit Real-Time App)

The trained model is deployed as a Streamlit dashboard:

- Text input box for live user text
- On click of **Analyze**, the app:
  1. Cleans the input using the same preprocessing as training
  2. Transforms it via the TF-IDF vectorizer
  3. Runs inference with the Logistic Regression model
  4. Displays predicted sentiment as **Negative**, **Neutral**, or **Positive**
  5. Shows class probabilities as a bar chart
  6. Reports latency in milliseconds

A simple rule-based override considers explicitly positive/negative emojis, making the system more intuitive for informal social media inputs.

## 6. Real-Time Testing & Experiments (AI Exploration)

Several experiments are performed to explore model behavior:

- **Unexpected inputs:**  
  - Very short texts  
  - Mixed or conflicting sentiment phrases  
  - Inputs containing only emojis  

- **Real-world inputs:**  
  - Manually written sentences  
  - Simulated tweets with slang or informal language  

- **Modified conditions:**  
  - Adding emojis to neutral text  
  - Slightly changing wording or intensity of sentiment  

For each scenario, the change in prediction and confidence is observed and discussed, illustrating how the model generalizes and where it struggles (e.g., sarcasm, heavy slang).

## 7. How to Run

1. Install dependencies:
2. Train the model (if `model.pkl` and `vectorizer.pkl` are not present):
3. Start the Streamlit app:
4. Open the provided URL in a browser, enter text, and view live sentiment predictions with latency and probability visualization.
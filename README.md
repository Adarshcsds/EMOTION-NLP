# Emotion NLP — 6-Class Emotion Classification

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://emotion-nlp-zf8yfjhxfn3apprbkw92oaj.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit--learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Deployed%20with-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

A complete end-to-end NLP project that classifies text into **6 emotions** using **TF-IDF feature extraction** and **balanced Logistic Regression**, with an interactive **Streamlit web application** for real-time predictions.

## 🚀 Live Demo

**Try the deployed application:**

https://emotion-nlp-zf8yfjhxfn3apprbkw92oaj.streamlit.app/

Enter a sentence, and the application returns the predicted emotion along with the model's probability distribution across all six classes.

## 📌 Project Overview

This project covers the complete machine-learning workflow:

```text
Raw Text
   ↓
Text Preprocessing
   ↓
Emotion Label Encoding
   ↓
Train / Test Split
   ↓
TF-IDF Vectorization
   ↓
Balanced Logistic Regression
   ↓
Model Evaluation
   ↓
Model Serialization (.pkl)
   ↓
Streamlit Deployment
```

The model predicts one of these six emotions:

| Label | Emotion |
|------:|---------|
| 0 | Sadness |
| 1 | Anger |
| 2 | Love |
| 3 | Surprise |
| 4 | Fear |
| 5 | Joy |

## 📊 Model Performance

The final model uses `class_weight='balanced'` to address the class imbalance in the dataset.

| Metric | Score |
|---|---:|
| Accuracy | **88.59%** |
| Macro Precision | **0.83** |
| Macro Recall | **0.88** |
| Macro F1-Score | **0.85** |
| Weighted F1-Score | **0.89** |

### Classification Results

| Emotion | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Sadness | 0.95 | 0.89 | 0.92 |
| Anger | 0.87 | 0.90 | 0.89 |
| Love | 0.76 | 0.91 | 0.83 |
| Surprise | 0.65 | 0.85 | 0.74 |
| Fear | 0.84 | 0.83 | 0.84 |
| Joy | 0.93 | 0.89 | 0.91 |

## 🧠 Why Balanced Logistic Regression?

The dataset is imbalanced, with substantially more examples for some emotions than others. Using:

```python
LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)
```

helps the classifier give more importance to under-represented classes. In this project, the balanced model improved the overall accuracy from **86.16% to 88.59%** and improved macro F1 from **0.80 to 0.85**.

## 🔎 Example Prediction

Example input:

```text
I am very afraid of this situation.
```

The application transforms the text with the same fitted TF-IDF vectorizer used during training, then predicts the emotion with the saved Logistic Regression model.

The UI also displays the probability assigned to each of the six emotions.

## 🛠️ Tech Stack

- **Python**
- **Pandas / NumPy** — data handling
- **NLTK / text preprocessing** — NLP preprocessing
- **Scikit-learn** — TF-IDF, Logistic Regression, evaluation
- **Joblib** — model serialization
- **Streamlit** — interactive web app and deployment
- **Git / GitHub** — version control

## 📂 Repository Structure

```text
EMOTION-NLP/
│
├── app.py                    # Streamlit application
├── nlp.ipynb                 # Complete model development notebook
├── logistic_model.pkl        # Trained Logistic Regression model
├── tfidf_vectorizer.pkl      # Fitted TF-IDF vectorizer
├── emotion_mapping.pkl      # Emotion-to-label mapping
├── requirements.txt          # Python dependencies
└── .gitignore                # Ignored local/runtime files
```

## ⚙️ Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/Adarshcsds/EMOTION-NLP.git
cd EMOTION-NLP
```

### 2. Create and activate a virtual environment

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit app

```bash
streamlit run app.py
```

Open the local URL shown by Streamlit, usually:

```text
http://localhost:8501
```

## 💡 Key Learning Outcomes

This project helped demonstrate:

- How text is converted into numerical features with **TF-IDF**
- How **Logistic Regression** can perform multi-class emotion classification
- How class imbalance affects model behavior
- Why `class_weight="balanced"` can improve minority-class performance
- How to evaluate a multi-class classifier with **precision, recall, F1-score, and accuracy**
- How to save trained preprocessing and model objects with **Joblib**
- How to turn a notebook experiment into a deployable **Streamlit application**

## ⚠️ Limitations

This project uses TF-IDF and Logistic Regression, so it primarily learns statistical relationships between words and labels. It does not have the contextual understanding of transformer-based language models.

As a result, very short, ambiguous, or context-dependent sentences can occasionally be misclassified even when overall validation performance is strong.

A natural next step would be to compare this baseline against **word embeddings and transformer-based models such as DistilBERT or BERT**.

## 🔮 Future Improvements

- Add a confusion-matrix visualization to the web app
- Add batch prediction for CSV/text-file input
- Experiment with n-grams and TF-IDF hyperparameters
- Compare Logistic Regression with Linear SVM and other classifiers
- Evaluate word embeddings
- Fine-tune a transformer model for contextual emotion understanding
- Add automated tests and deployment CI

## 👨‍💻 Author

**Adarsh Dubey**  
GitHub: https://github.com/Adarshcsds

## ⭐ If You Find This Project Useful

Consider giving the repository a ⭐ on GitHub and trying the live demo.
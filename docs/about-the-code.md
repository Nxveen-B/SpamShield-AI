# Code overview

## Streamlit app

[`app.py`](../app.py) loads the serialized TF-IDF vectorizer and Multinomial Naive Bayes classifier from the repository root. Streamlit caches the artifacts for the running app process. For each submitted message, the app:

1. Converts the text to lowercase and tokenizes it with NLTK.
2. Removes non-alphanumeric tokens and English stopwords.
3. Stems the remaining words with the Porter Stemmer.
4. Transforms the processed text with the saved TF-IDF vectorizer.
5. Predicts ham (`0`) or spam (`1`) and displays confidence if the classifier provides probabilities.

The app uses the same preprocessing steps as the training notebook. Changing tokenization, stopwords, stemming, or vectorizer settings requires retraining or validating the model artifacts.

## Training notebook

[`notebooks/spam-detection.ipynb`](../notebooks/spam-detection.ipynb) reads the SMS Spam Collection from `dataset/spam.csv`, cleans the columns, removes duplicate rows, and transforms the message text. It explores several classifiers and saves the TF-IDF vectorizer and Multinomial Naive Bayes model as `vectorizer.pkl` and `model.pkl` in the repository root.

The deployed app uses the Multinomial Naive Bayes model. The notebook and its PDF export are provided for training and exploration, not required to run the app.

## Runtime artifacts and dependencies

- `model.pkl`: trained Multinomial Naive Bayes classifier.
- `vectorizer.pkl`: fitted TF-IDF vectorizer with up to 3,000 features.
- `requirements.txt`: Python dependencies for the Streamlit app. scikit-learn and NumPy are pinned to versions compatible with these serialized artifacts.
- `nltk.txt`: NLTK data packages installed by Streamlit Community Cloud.

Pickle files should only be loaded from a trusted source. Retraining or replacing the artifacts may require updating dependency pins and re-testing the app.

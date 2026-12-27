# SpamShield AI

A Streamlit app that classifies message text as spam or legitimate (ham). The bundled model was trained on the SMS Spam Collection dataset; it is a text classifier, not an email-header, attachment, or link-security scanner.

![SpamShield AI preview](assets/app-preview.png)

## Features

- Classify pasted message text with the bundled TF-IDF and Multinomial Naive Bayes model.
- Show the predicted class and model confidence when available.
- Try the built-in ham and spam examples.
- Explore model training and evaluation in the Jupyter notebook.

## Repository layout

```text
.
├── .gitignore
├── app.py
├── model.pkl
├── vectorizer.pkl
├── requirements.txt
├── nltk.txt
├── assets/
│   └── app-preview.png
├── dataset/
│   ├── spam.csv
│   └── spam detection dataset.zip
├── docs/
│   ├── about-the-code.md
│   └── archive/
│       ├── about-the-code-legacy.md
│       └── legacy-training-code.txt
└── notebooks/
    ├── spam-detection.ipynb
    └── spam-detection-jupyter.pdf
```

The app entry point, model files, dependency manifest, and NLTK resource manifest stay at the repository root for simple local runs and Streamlit Community Cloud deployment.

## Run locally

Use Python 3.12 to match the serialized model dependencies.

```powershell
git clone https://github.com/arindal1/email-spam-detector.git
cd email-spam-detector
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt'); nltk.download('punkt_tab')"
python -m streamlit run app.py
```

On macOS or Linux, activate the environment with:

```bash
source .venv/bin/activate
```

## Deploy on Streamlit Community Cloud

1. Push the repository to GitHub, including `app.py`, `model.pkl`, `vectorizer.pkl`, `requirements.txt`, and `nltk.txt`.
2. Create an app from the repository and select the `main` branch.
3. Set the main file path to `app.py` and select Python 3.12.
4. Deploy. The `nltk.txt` manifest installs `stopwords`, `punkt`, and `punkt_tab` during setup.

The app does not require credentials or Streamlit secrets. Do not commit `.streamlit/secrets.toml` or other secrets.

## Explore model training

Install the optional notebook dependencies and launch the notebook:

```bash
python -m pip install pandas matplotlib seaborn xgboost jupyter
jupyter notebook notebooks/spam-detection.ipynb
```

The notebook loads `dataset/spam.csv` and writes the trained artifacts to the repository root. See [the code overview](docs/about-the-code.md) for the preprocessing and model details.

## Dataset and limitations

The dataset is the [SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset), with messages labeled as spam or ham. Model predictions can be wrong; verify suspicious messages independently. The app analyzes message text only and does not inspect email headers, links, or attachments.

## Contributing

Issues and pull requests are welcome. Before opening a pull request, confirm the app starts locally and that a sample spam message produces a prediction.

## License

This repository does not currently include a license file. Add a license if you intend to grant others permission to reuse or distribute the project.

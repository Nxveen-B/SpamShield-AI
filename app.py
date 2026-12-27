
import pickle
import string
from pathlib import Path

import nltk
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="SpamShield AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

APP_DIR = Path(__file__).resolve().parent

SAMPLES = {
    "Legitimate email": (
        "Hey, are we still meeting for lunch tomorrow? Let me know."
    ),
    "Spam message": (
        "Congratulations! You have won a free prize. "
        "Claim your cash reward now by clicking this link."
    ),
}

# --------------------------------------------------
# NLTK RESOURCE INITIALIZATION
# --------------------------------------------------

NLTK_DATA_DIR = Path.home() / "nltk_data"

NLTK_DATA_DIR.mkdir(parents=True, exist_ok=True)

if str(NLTK_DATA_DIR) not in nltk.data.path:
    nltk.data.path.insert(0, str(NLTK_DATA_DIR))

@st.cache_resource(show_spinner=False)
def load_nlp_resources():

    required_resources = [
        "stopwords",
        "punkt",
        "punkt_tab",
    ]

    resource_paths = {
        "stopwords": "corpora/stopwords",
        "punkt": "tokenizers/punkt",
        "punkt_tab": "tokenizers/punkt_tab",
    }

    for resource in required_resources:

        try:
            nltk.data.find(resource_paths[resource])

        except LookupError:

            downloaded = nltk.download(
                resource,
                download_dir=str(NLTK_DATA_DIR),
                quiet=True,
            )

            if not downloaded:
                raise RuntimeError(
                    f"Unable to download NLTK resource: {resource}"
                )

            # Verify that the resource is available
            try:
                nltk.data.find(resource_paths[resource])

            except LookupError:
                raise RuntimeError(
                    f"NLTK resource verification failed: {resource}"
                )

    stop_words = set(stopwords.words("english"))
    stemmer = PorterStemmer()

    return stop_words, stemmer

try:

    with st.spinner("Initializing NLP resources..."):
        STOP_WORDS, STEMMER = load_nlp_resources()

except Exception as error:

    st.error(
        "Unable to initialize NLP resources. "
        "Please check your internet connection and deployment logs."
    )

    st.exception(error)
    st.stop()

# --------------------------------------------------
# MODEL
# --------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_artifacts():

    with (APP_DIR / "vectorizer.pkl").open("rb") as file:
        vectorizer = pickle.load(file)

    with (APP_DIR / "model.pkl").open("rb") as file:
        model = pickle.load(file)

    return vectorizer, model

# --------------------------------------------------
# TEXT PREPROCESSING
# --------------------------------------------------

def transform_text(text: str) -> str:

    tokens = nltk.word_tokenize(text.lower())

    filtered_tokens = (
        token
        for token in tokens
        if token.isalnum()
        and token not in STOP_WORDS
        and token not in string.punctuation
    )

    return " ".join(
        STEMMER.stem(token) for token in filtered_tokens
    )

# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

def load_sample(sample: str):
    st.session_state.email_input = SAMPLES[sample]

def clear_input():
    st.session_state.email_input = ""

# --------------------------------------------------
# DARK AI STUDIO THEME
# --------------------------------------------------

st.markdown(
    """
    <style>

    /* GLOBAL */

    .stApp {
        background:
            radial-gradient(
                ellipse at 15% 0%,
                rgba(79, 70, 229, 0.12),
                transparent 38%
            ),
            radial-gradient(
                ellipse at 90% 20%,
                rgba(14, 165, 233, 0.08),
                transparent 35%
            ),
            #080b14;

        color: #e5e7eb;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    [data-testid="stToolbar"] {
        right: 1rem;
    }

    .block-container {
        max-width: 1050px;
        padding: 3rem 1.5rem 2rem;
    }

    /* TEXT */

    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li {
        color: #a1a9bd;
    }

    [data-testid="stMarkdownContainer"] h1,
    [data-testid="stMarkdownContainer"] h2,
    [data-testid="stMarkdownContainer"] h3,
    [data-testid="stMarkdownContainer"] h4 {
        color: #f1f5f9;
        letter-spacing: -0.4px;
    }

    [data-testid="stCaptionContainer"] p {
        color: #77839b;
    }

    /* BRAND */

    .brand {
        font-size: 1.45rem;
        font-weight: 800;
        letter-spacing: -0.7px;
        color: #f8fafc;
    }

    .brand-icon {
        color: #818cf8;
    }

    .brand-highlight {
        color: #818cf8;
    }

    .top-note {
        color: #77839b;
        font-size: 0.78rem;
        text-align: right;
        letter-spacing: 1px;
        text-transform: uppercase;
    }

    .status {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        border: 1px solid rgba(52, 211, 153, 0.2);
        background: rgba(16, 185, 129, 0.08);
        color: #6ee7b7;
        padding: 6px 12px;
        border-radius: 30px;
        font-size: 0.75rem;
        font-weight: 600;
    }

    .status-dot {
        height: 7px;
        width: 7px;
        background: #34d399;
        border-radius: 50%;
        display: inline-block;
        box-shadow: 0 0 10px #34d399;
    }

    /* HERO */

    .hero {
        text-align: center;
        padding: 3rem 0 2rem;
    }

    .hero-icon {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 62px;
        height: 62px;
        border-radius: 18px;
        font-size: 1.8rem;
        color: #a5b4fc;
        background: rgba(99, 102, 241, 0.13);
        border: 1px solid rgba(129, 140, 248, 0.25);
        box-shadow: 0 0 35px rgba(99, 102, 241, 0.12);
    }

    .hero h1 {
        font-size: clamp(2rem, 5vw, 3rem);
        font-weight: 800;
        margin: 1.1rem 0 0.6rem;
        color: #f8fafc;
        letter-spacing: -1.5px;
    }

    .hero h1 span {
        color: #818cf8;
    }

    .hero p {
        font-size: 0.95rem;
        color: #8994aa;
        max-width: 540px;
        margin: auto;
        line-height: 1.7;
    }

    /* CARDS */

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(17, 24, 39, 0.72);
        border: 1px solid #252e42;
        border-radius: 16px;
        box-shadow: 0 15px 45px rgba(0, 0, 0, 0.16);
    }

    /* INPUT */

    [data-testid="stTextArea"] label {
        color: #dce3f2;
        font-weight: 600;
    }

    [data-testid="stTextArea"] textarea {
        background: #0c1220 !important;
        color: #e2e8f0 !important;
        border: 1px solid #2b354b !important;
        border-radius: 11px !important;
        font-size: 0.92rem !important;
        line-height: 1.7 !important;
        padding: 15px !important;
        transition: border 0.2s ease;
    }

    [data-testid="stTextArea"] textarea:focus {
        border-color: #818cf8 !important;
        box-shadow: 0 0 0 2px rgba(129, 140, 248, 0.12) !important;
    }

    [data-testid="stTextArea"] textarea::placeholder {
        color: #58647b !important;
    }

    /* BUTTONS */

    .stButton > button {
        border-radius: 10px;
        min-height: 43px;
        font-weight: 600;
        font-size: 0.87rem;
        transition: all 0.2s ease;
    }

    .stButton > button[kind="primary"] {
        background: #6366f1 !important;
        color: #ffffff !important;
        border: 1px solid #6366f1 !important;
    }

    .stButton > button[kind="primary"]:hover {
        background: #4f46e5 !important;
        border-color: #818cf8 !important;
        box-shadow: 0 0 22px rgba(99, 102, 241, 0.25);
        transform: translateY(-1px);
    }

    .stButton > button[kind="secondary"] {
        background: #151d2d !important;
        color: #cbd5e1 !important;
        border: 1px solid #303b52 !important;
    }

    .stButton > button[kind="secondary"]:hover {
        background: #202b40 !important;
        border-color: #6366f1 !important;
        color: #ffffff !important;
    }

    /* DIVIDERS */

    hr {
        border-color: #222b3d !important;
    }

    /* RESULT PANELS */

    .result-spam {
        padding: 18px;
        border-radius: 12px;
        background: rgba(239, 68, 68, 0.08);
        border: 1px solid rgba(248, 113, 113, 0.25);
    }

    .result-ham {
        padding: 18px;
        border-radius: 12px;
        background: rgba(16, 185, 129, 0.08);
        border: 1px solid rgba(52, 211, 153, 0.25);
    }

    .result-title {
        font-size: 1.25rem;
        font-weight: 750;
        margin-bottom: 8px;
    }

    .result-spam .result-title {
        color: #f87171;
    }

    .result-ham .result-title {
        color: #34d399;
    }

    .result-description {
        font-size: 0.88rem;
        color: #a1a9bd;
        line-height: 1.6;
    }

    .confidence-label {
        font-size: 0.78rem;
        color: #8994aa;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .confidence-value {
        font-size: 1.8rem;
        font-weight: 800;
        color: #c7d2fe;
        margin-top: 5px;
    }

    [data-testid="stProgressBar"] > div {
        background: #252e42;
    }

    [data-testid="stProgressBar"] > div > div {
        background: #818cf8;
    }

    /* EXPANDER */

    [data-testid="stExpander"] {
        background: #111827;
        border: 1px solid #252e42;
        border-radius: 12px;
    }

    [data-testid="stExpander"] summary {
        color: #e2e8f0;
    }

    [data-testid="stExpander"] details {
        background: #111827;
        border-radius: 12px;
    }

    /* FOOTER */

    .footer {
        text-align: center;
        color: #64718a;
        font-size: 0.78rem;
        padding-top: 15px;
        line-height: 2;
    }

    .footer span {
        color: #818cf8;
    }

    /* RESPONSIVE */

    @media (max-width: 640px) {

        .block-container {
            padding: 2rem 1rem 1rem;
        }

        .hero {
            padding: 2rem 0 1.5rem;
        }

        .top-note {
            text-align: left;
            margin-top: 8px;
        }
    }

    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------
# HEADER
# --------------------------------------------------

brand_col, note_col = st.columns(
    [3, 2],
    vertical_alignment="center",
)

with brand_col:

    st.markdown(
        """
        <div class="brand">
            <span class="brand-icon">⬡</span>
            SpamShield <span class="brand-highlight">AI</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

with note_col:

    st.markdown(
        """
        <div style="text-align:right;">
            <span class="status">
                <span class="status-dot"></span>
                AI ENGINE READY
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.divider()

# --------------------------------------------------
# HERO SECTION
# --------------------------------------------------

st.markdown(
    """
    <div class="hero">
        <div class="hero-icon">✉</div>
        <h1>Smart Email <span>Detection</span></h1>
        <p>
            Protect your inbox with intelligent machine learning.
            Analyze suspicious messages and identify unwanted emails
            in seconds.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------
# EMAIL ANALYZER
# --------------------------------------------------

with st.container(border=True):

    st.markdown("### ✉ Email Analyzer")

    st.caption(
        "Paste your email content below to analyze its authenticity."
    )

    editor_col, sample_col = st.columns(
        [3, 1],
        gap="large",
    )

    with editor_col:

        email_text = st.text_area(
            "Email Content",
            placeholder=(
                "Paste your email or message here...\n\n"
                "Example: Congratulations! You have won a prize..."
            ),
            height=190,
            key="email_input",
        )

        st.caption(
            "Your message is analyzed by the model running in this app."
        )

        analyze_col, clear_col = st.columns([3, 1])

        with analyze_col:

            analyze = st.button(
                "⚡  Analyze Email",
                type="primary",
                use_container_width=True,
            )

        with clear_col:

            st.button(
                "↻  Clear",
                use_container_width=True,
                on_click=clear_input,
            )

    with sample_col:

        st.markdown("#### Quick Examples")

        st.caption("Test the model with sample messages.")

        st.button(
            "✉  Sample HAM",
            use_container_width=True,
            on_click=load_sample,
            args=("Legitimate email",),
        )

        st.button(
            "⚠  Sample SPAM",
            use_container_width=True,
            on_click=load_sample,
            args=("Spam message",),
        )

        st.divider()

        st.markdown(
            """
            <div style="
                font-size:0.78rem;
                color:#818cf8;
                font-weight:600;
                margin-bottom:8px;">
                CLASSIFICATION TYPES
            </div>

            <div style="
                font-size:0.82rem;
                color:#a1a9bd;
                line-height:2;">

                <span style="color:#34d399;">●</span>
                HAM — Legitimate Email<br>

                <span style="color:#f87171;">●</span>
                SPAM — Unwanted Email

            </div>
            """,
            unsafe_allow_html=True,
        )

# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if analyze:

    if not email_text.strip():

        st.warning(
            "Please enter an email or message before analyzing."
        )

    else:

        try:

            with st.spinner("Analyzing email with AI..."):

                vectorizer, model = load_artifacts()

                processed_text = transform_text(email_text)

                features = vectorizer.transform(
                    [processed_text]
                )

                prediction = model.predict(features)[0]

                confidence = None

                if (
                    hasattr(model, "predict_proba")
                    and hasattr(model, "classes_")
                ):

                    probabilities = model.predict_proba(features)[0]

                    class_index = list(model.classes_).index(
                        prediction
                    )

                    confidence = float(
                        probabilities[class_index]
                    )

            st.markdown("")
            st.markdown("### Analysis Result")

            with st.container(border=True):

                result_col, confidence_col = st.columns(
                    [3, 1],
                    vertical_alignment="center",
                )

                with result_col:

                    if prediction == 1:

                        st.markdown(
                            """
                            <div class="result-spam">

                                <div class="result-title">
                                    ● Spam Detected
                                </div>

                                <div class="result-description">
                                    This message appears suspicious.
                                    Avoid clicking unknown links or
                                    sharing personal information.
                                </div>

                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    else:

                        st.markdown(
                            """
                            <div class="result-ham">

                                <div class="result-title">
                                    ● Legitimate Email
                                </div>

                                <div class="result-description">
                                    This message appears legitimate
                                    based on the trained model's
                                    analysis.
                                </div>

                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                with confidence_col:

                    if confidence is not None:

                        st.markdown(
                            '<div class="confidence-label">'
                            'Model Confidence</div>',
                            unsafe_allow_html=True,
                        )

                        st.markdown(
                            f'<div class="confidence-value">'
                            f'{confidence:.1%}</div>',
                            unsafe_allow_html=True,
                        )

                        st.progress(confidence)

                    else:

                        st.caption(
                            "Confidence score unavailable for this model."
                        )

                st.caption(
                    "Note: Predictions are model-based and may not "
                    "always be correct. Verify suspicious emails "
                    "before taking action."
                )

        except Exception as error:

            st.error(
                f"Unable to analyze the email: {error}"
            )

# --------------------------------------------------
# MODEL INFORMATION
# --------------------------------------------------

st.markdown("")

with st.expander("🧠  About the AI Model"):

    st.markdown("#### Text Preprocessing")

    st.write(
        "The input text is converted to lowercase, tokenized, "
        "filtered to alphanumeric words, stripped of English "
        "stopwords, and stemmed using the Porter Stemmer."
    )

    st.markdown("#### Feature Extraction")

    st.write(
        "TF-IDF (Term Frequency-Inverse Document Frequency) "
        "converts processed text into numerical features. "
        "The vectorizer uses up to 3,000 features."
    )

    st.markdown("#### Classification")

    st.write(
        "A trained Multinomial Naive Bayes classifier predicts "
        "whether the email is spam or legitimate."
    )

    st.markdown("#### Model Experiments")

    st.write(
        "The project notebook also compares other Naive Bayes "
        "variants, SVM, Logistic Regression, tree-based "
        "classifiers, and ensemble models."
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    """
    <div class="footer">

        <span>⬡ SpamShield AI</span>

        <br>

        Machine Learning • NLP • Email Security

        <br>

        Built with Python and Streamlit

    </div>
    """,
    unsafe_allow_html=True,
)
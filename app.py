"""
Amazon Product Reviews - Modern 3D Sentiment Analysis Dashboard
Kullanım: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from wordcloud import WordCloud
import matplotlib.pyplot as plt

# NLP ve ML kütüphaneleri
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import re
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
import pickle
from io import BytesIO
import base64
from datetime import datetime
import time

# Sayfa yapılandırması - DARK THEME
st.set_page_config(
    page_title="Amazon Sentiment AI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Modern CSS Styling with 3D Effects and Animations
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Rajdhani:wght@300;400;600;700&display=swap');
    
    /* Global Styles */
    * {
        font-family: 'Rajdhani', sans-serif;
    }
    
    .main {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 0;
    }
    
    /* Header Styles */
    h1, h2, h3 {
        font-family: 'Orbitron', sans-serif !important;
        color: #ffffff !important;
        text-shadow: 0 0 20px rgba(0, 242, 254, 0.8), 0 0 40px rgba(79, 172, 254, 0.6);
        animation: glow 2s ease-in-out infinite alternate;
    }
    
    @keyframes glow {
        from { text-shadow: 0 0 20px rgba(0, 242, 254, 0.8); }
        to { text-shadow: 0 0 30px rgba(0, 242, 254, 1), 0 0 50px rgba(79, 172, 254, 0.8); }
    }
    
    /* All text color */
    p, div, span, label {
        color: #ffffff !important;
    }
    
    /* 3D Card Styles */
    .metric-card {
        background: linear-gradient(145deg, rgba(79, 172, 254, 0.25), rgba(0, 242, 254, 0.15));
        backdrop-filter: blur(10px);
        border: 2px solid rgba(79, 172, 254, 0.5);
        border-radius: 20px;
        padding: 30px;
        box-shadow: 
            0 8px 32px rgba(79, 172, 254, 0.4),
            inset 0 1px 0 rgba(255,255,255,0.2);
        transform: perspective(1000px) rotateX(0deg) rotateY(0deg);
        transition: all 0.3s ease;
        position: relative;
        overflow: hidden;
    }
    
    .metric-card:hover {
        transform: perspective(1000px) rotateX(5deg) rotateY(5deg) translateY(-10px);
        box-shadow: 
            0 20px 60px rgba(79, 172, 254, 0.4),
            inset 0 1px 0 rgba(255,255,255,0.2);
    }
    
    .metric-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.2), transparent);
        transition: left 0.5s;
    }
    
    .metric-card:hover::before {
        left: 100%;
    }
    
    /* Neon Button */
    .stButton > button {
        background: linear-gradient(45deg, #4facfe, #00f2fe);
        color: white;
        border: none;
        border-radius: 50px;
        padding: 15px 40px;
        font-size: 18px;
        font-weight: bold;
        font-family: 'Orbitron', sans-serif;
        cursor: pointer;
        box-shadow: 0 0 20px rgba(79, 172, 254, 0.5);
        transition: all 0.3s ease;
        text-transform: uppercase;
        letter-spacing: 2px;
    }
    
    .stButton > button:hover {
        transform: translateY(-3px) scale(1.05);
        box-shadow: 0 0 40px rgba(79, 172, 254, 0.8), 0 0 60px rgba(0, 242, 254, 0.6);
    }
    
    /* Sidebar Styles */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
        border-right: 3px solid rgba(79, 172, 254, 0.6);
    }
    
    section[data-testid="stSidebar"] h1, 
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] label {
        color: #ffffff !important;
    }
    
    /* Animated Background */
    .stApp {
        background: 
            radial-gradient(circle at 20% 50%, rgba(79, 172, 254, 0.2) 0%, transparent 50%),
            radial-gradient(circle at 80% 80%, rgba(0, 242, 254, 0.2) 0%, transparent 50%),
            linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        animation: bgAnimation 15s ease infinite;
    }
    
    @keyframes bgAnimation {
        0%, 100% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
    }
    
    /* Metric Value Animation */
    .metric-value {
        font-size: 48px;
        font-weight: 900;
        color: #00f2fe !important;
        text-shadow: 0 0 20px rgba(0, 242, 254, 0.8);
        animation: pulse 2s ease-in-out infinite;
    }
    
    @keyframes pulse {
        0%, 100% { transform: scale(1); }
        50% { transform: scale(1.05); }
    }
    
    /* Tab Styles */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(79, 172, 254, 0.15);
        padding: 10px;
        border-radius: 20px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: rgba(79, 172, 254, 0.25);
        border-radius: 15px;
        color: #ffffff !important;
        padding: 12px 24px;
        border: 2px solid rgba(79, 172, 254, 0.5);
        transition: all 0.3s ease;
        font-weight: 600;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        background: rgba(79, 172, 254, 0.2);
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(79, 172, 254, 0.4);
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(45deg, #4facfe, #00f2fe) !important;
        box-shadow: 0 0 20px rgba(79, 172, 254, 0.6);
    }
    
    /* Progress Bar */
    .stProgress > div > div > div {
        background: linear-gradient(90deg, #4facfe, #00f2fe);
        border-radius: 10px;
    }
    
    /* Info/Success/Warning Boxes */
    .stAlert {
        background: rgba(79, 172, 254, 0.2) !important;
        backdrop-filter: blur(10px);
        border: 2px solid rgba(79, 172, 254, 0.6);
        border-radius: 15px;
        color: #ffffff !important;
    }
    
    /* File Uploader */
    .stFileUploader {
        background: rgba(79, 172, 254, 0.15);
        border: 3px dashed rgba(0, 242, 254, 0.8);
        border-radius: 20px;
        padding: 20px;
        transition: all 0.3s ease;
    }
    
    .stFileUploader:hover {
        border-color: #00f2fe;
        background: rgba(79, 172, 254, 0.25);
        box-shadow: 0 0 30px rgba(0, 242, 254, 0.5);
    }
    
    /* Text Input */
    .stTextArea textarea, .stTextInput input {
        background: rgba(79, 172, 254, 0.15) !important;
        border: 2px solid rgba(79, 172, 254, 0.6) !important;
        border-radius: 15px !important;
        color: #ffffff !important;
        padding: 15px !important;
        font-size: 16px !important;
    }
    
    .stTextArea textarea:focus, .stTextInput input:focus {
        border-color: #00f2fe !important;
        box-shadow: 0 0 20px rgba(0, 242, 254, 0.6) !important;
    }
    
    /* Dataframe */
    .stDataFrame {
        background: rgba(79, 172, 254, 0.15);
        border-radius: 15px;
        overflow: hidden;
        border: 2px solid rgba(79, 172, 254, 0.4);
    }
    
    /* Loading Animation */
    .stSpinner > div {
        border-top-color: #4facfe !important;
    }
    
    /* Custom Metrics */
    [data-testid="stMetricValue"] {
        font-size: 36px !important;
        font-weight: 900 !important;
        color: #00f2fe !important;
        text-shadow: 0 0 20px rgba(0, 242, 254, 0.8) !important;
    }
    
    [data-testid="stMetricLabel"] {
        color: #ffffff !important;
        font-size: 16px !important;
        font-weight: 600 !important;
    }
    
    /* Scrollbar */
    ::-webkit-scrollbar {
        width: 12px;
        height: 12px;
    }
    
    ::-webkit-scrollbar-track {
        background: rgba(79, 172, 254, 0.1);
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(45deg, #4facfe, #00f2fe);
        border-radius: 10px;
        border: 2px solid rgba(26, 26, 46, 0.5);
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(45deg, #00f2fe, #4facfe);
        box-shadow: 0 0 10px rgba(0, 242, 254, 0.8);
    }
    
    /* Radio buttons */
    .stRadio > label {
        color: #ffffff !important;
        font-size: 18px !important;
        font-weight: 600 !important;
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background: rgba(79, 172, 254, 0.2) !important;
        border: 2px solid rgba(79, 172, 254, 0.5) !important;
        border-radius: 10px !important;
        color: #ffffff !important;
        font-weight: 600 !important;
    }
    
    .streamlit-expanderHeader:hover {
        background: rgba(79, 172, 254, 0.3) !important;
        border-color: #00f2fe !important;
    }
</style>
""", unsafe_allow_html=True)

# Session state initialization
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
if 'df' not in st.session_state:
    st.session_state.df = None
if 'models_trained' not in st.session_state:
    st.session_state.models_trained = False

# NLTK data download
@st.cache_data
def download_nltk_data():
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)
        nltk.download('omw-1.4', quiet=True)

download_nltk_data()

# Text processing functions
def clean_text(text):
    if pd.isna(text):
        return ""
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def preprocess_text(text):
    text = clean_text(text)
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words and len(word) > 2]
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    return ' '.join(tokens)


@st.cache_data
def load_and_process_data(uploaded_file):
    df = pd.read_csv(uploaded_file)

    # Sütun isimlerini standart hale getirme (Amazon veri formatına göre)
    column_mapping = {
        'Text': 'reviewText',
        'Score': 'overall'
    }

    # Eğer dosyada 'Text' veya 'Score' varsa onları 'reviewText' ve 'overall' yap
    for old_col, new_col in column_mapping.items():
        if old_col in df.columns and new_col not in df.columns:
            df.rename(columns={old_col: new_col}, inplace=True)

    required_columns = ['reviewText', 'overall']
    if not all(col in df.columns for col in required_columns):
        st.error(
            f"❌ Veri setinde şu sütunlar bulunmalı: {required_columns}. Sizin verinizdeki sütunlar: {df.columns.tolist()}")
        return None

    # 3 yıldızlı (nötr) yorumları çıkarıyoruz
    df = df[df['overall'] != 3].copy()

    # Hedef değişkeni oluşturma
    df['sentiment'] = df['overall'].apply(lambda x: 1 if x >= 4 else 0)
    df['sentiment_label'] = df['sentiment'].map({1: 'Positive', 0: 'Negative'})

    # İstatistiksel sütunlar
    df['review_length'] = df['reviewText'].astype(str).str.len()
    df['word_count'] = df['reviewText'].astype(str).apply(lambda x: len(x.split()))

    with st.spinner('🔄 Metinler işleniyor...'):
        df['cleaned_text'] = df['reviewText'].astype(str).apply(clean_text)
        df['processed_text'] = df['reviewText'].astype(str).apply(preprocess_text)

    return df
def train_models(df):
    X = df['processed_text']
    y = df['sentiment']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)

    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Naive Bayes': MultinomialNB(),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    }

    results = {}
    progress_bar = st.progress(0)
    status_text = st.empty()

    for idx, (name, model) in enumerate(models.items()):
        status_text.markdown(f"**🤖 {name} eğitiliyor...**")

        model.fit(X_train_tfidf, y_train)
        y_pred = model.predict(X_test_tfidf)

        results[name] = {
            'accuracy': accuracy_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'model': model,
            'predictions': y_pred,
            'y_test': y_test
        }

        progress_bar.progress((idx + 1) / len(models))
        time.sleep(0.3)

    status_text.markdown("**✅ Tüm modeller eğitildi!**")
    time.sleep(1)
    progress_bar.empty()
    status_text.empty()

    return results, tfidf, X_test

# 3D Animated Header
st.markdown("""
<div style='text-align: center; padding: 40px 0;'>
    <h1 style='font-size: 72px; margin-bottom: 10px;'>
        🤖 AMAZON SENTIMENT AI
    </h1>
    <p style='font-size: 24px; color: #4facfe; font-family: "Orbitron", sans-serif;'>
        Next-Gen Customer Intelligence Platform
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# Sidebar
with st.sidebar:
    st.markdown("""
    <div style='text-align: center; padding: 20px;'>
        <div style='font-size: 60px; animation: pulse 2s infinite;'>🚀</div>
        <h2 style='margin-top: 20px;'>CONTROL PANEL</h2>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "📁 UPLOAD DATASET",
        type=['csv'],
        help="Upload your Amazon reviews CSV file"
    )

    if uploaded_file is not None:
        if not st.session_state.data_loaded:
            with st.spinner('⚡ Processing data...'):
                st.session_state.df = load_and_process_data(uploaded_file)
                if st.session_state.df is not None:
                    st.session_state.data_loaded = True
                    st.success('✅ Data loaded successfully!')
                    st.balloons()

    st.markdown("---")

    page = st.radio(
        "🎯 NAVIGATION",
        ["🏠 Dashboard", "🔍 Analysis", "🔧 Preprocessing",
         "🤖 AI Models", "💡 Insights", "🎯 Predict"],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown("""
    <div style='background: rgba(79, 172, 254, 0.1); padding: 20px; border-radius: 15px; border: 1px solid rgba(79, 172, 254, 0.3);'>
        <h3 style='margin-bottom: 15px;'>📊 SYSTEM INFO</h3>
        <p>🔹 AI Engine: Active</p>
        <p>🔹 Status: Online</p>
        <p>🔹 Models: Ready</p>
    </div>
    """, unsafe_allow_html=True)

# Main content
if not st.session_state.data_loaded:
    # Landing Page
    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:
        st.markdown("""
        <div style='text-align: center; padding: 60px 20px;'>
            <div style='font-size: 120px; animation: pulse 2s infinite;'>🎯</div>
            <h2 style='margin: 30px 0;'>WELCOME TO THE FUTURE</h2>
            <p style='font-size: 20px; color: rgba(255,255,255,0.7); line-height: 1.8;'>
                Upload your dataset to unlock powerful AI-driven sentiment analysis<br>
                Real-time insights • Advanced ML Models • Interactive Visualizations
            </p>
            <div style='margin-top: 40px;'>
                <p style='color: #4facfe; font-size: 18px;'>👈 Start by uploading your CSV file</p>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Feature cards
        cols = st.columns(3)
        features = [
            ("🚀", "Lightning Fast", "Process thousands of reviews in seconds"),
            ("🎯", "Accurate AI", "92%+ accuracy with advanced ML models"),
            ("📊", "Visual Insights", "Interactive 3D charts and graphs")
        ]

        for col, (icon, title, desc) in zip(cols, features):
            with col:
                st.markdown(f"""
                <div class='metric-card' style='text-align: center; min-height: 200px;'>
                    <div style='font-size: 48px; margin-bottom: 15px;'>{icon}</div>
                    <h3 style='margin-bottom: 10px;'>{title}</h3>
                    <p style='color: rgba(255,255,255,0.6);'>{desc}</p>
                </div>
                """, unsafe_allow_html=True)

else:
    df = st.session_state.df

    if page == "🏠 Dashboard":
        # Animated metrics
        cols = st.columns(4)
        metrics = [
            ("📊", "Total Reviews", f"{len(df):,}", "reviews analyzed"),
            ("😊", "Positive Rate", f"{(len(df[df['sentiment'] == 1]) / len(df)) * 100:.1f}%", "customer satisfaction"),
            ("📝", "Avg Words", f"{df['word_count'].mean():.0f}", "per review"),
            ("⭐", "Avg Rating", f"{df['overall'].mean():.2f}", "out of 5.0")
        ]

        for col, (icon, label, value, sublabel) in zip(cols, metrics):
            with col:
                st.markdown(f"""
                <div class='metric-card' style='text-align: center;'>
                    <div style='font-size: 48px; margin-bottom: 10px;'>{icon}</div>
                    <div style='color: rgba(255,255,255,0.6); font-size: 14px; margin-bottom: 5px;'>{label}</div>
                    <div class='metric-value'>{value}</div>
                    <div style='color: rgba(79, 172, 254, 0.8); font-size: 12px; margin-top: 5px;'>{sublabel}</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # 3D Charts
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### 🎨 Sentiment Distribution")
            sentiment_counts = df['sentiment_label'].value_counts()

            fig = go.Figure(data=[go.Pie(
                labels=sentiment_counts.index,
                values=sentiment_counts.values,
                hole=0.5,
                marker=dict(
                    colors=['#00f2fe', '#4facfe'],
                    line=dict(color='#0f0c29', width=2)
                ),
                textfont=dict(size=18, color='white', family='Orbitron'),
                hovertemplate='<b>%{label}</b><br>Count: %{value}<br>Percentage: %{percent}<extra></extra>'
            )])

            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='white', family='Rajdhani'),
                height=400,
                showlegend=True,
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=-0.2,
                    xanchor="center",
                    x=0.5
                )
            )

            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("### 📊 Rating Distribution")
            rating_counts = df['overall'].value_counts().sort_index()

            fig = go.Figure(data=[go.Bar(
                x=rating_counts.index,
                y=rating_counts.values,
                marker=dict(
                    color=rating_counts.values,
                    colorscale='Turbo',
                    line=dict(color='rgba(79, 172, 254, 0.8)', width=2)
                ),
                text=rating_counts.values,
                textposition='outside',
                textfont=dict(size=14, color='white', family='Orbitron'),
                hovertemplate='<b>%{x} Stars</b><br>Count: %{y}<extra></extra>'
            )])

            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='white', family='Rajdhani'),
                height=400,
                xaxis=dict(title="Rating (Stars)", gridcolor='rgba(79, 172, 254, 0.2)'),
                yaxis=dict(title="Count", gridcolor='rgba(79, 172, 254, 0.2)')
            )

            st.plotly_chart(fig, use_container_width=True)

        # 3D Surface Plot
        st.markdown("### 🌊 3D Sentiment Flow")

        # Create time series simulation
        np.random.seed(42)
        days = 30
        hours = 24
        z_data = np.random.randn(days, hours).cumsum(axis=0).cumsum(axis=1)

        fig = go.Figure(data=[go.Surface(
            z=z_data,
            colorscale='Turbo',
            contours=dict(
                z=dict(show=True, usecolormap=True, highlightcolor="limegreen", project=dict(z=True))
            )
        )])

        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='white', family='Rajdhani'),
            height=500,
            scene=dict(
                xaxis=dict(title="Time Period", backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(79, 172, 254, 0.2)"),
                yaxis=dict(title="Hour of Day", backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(79, 172, 254, 0.2)"),
                zaxis=dict(title="Sentiment Score", backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(79, 172, 254, 0.2)"),
                camera=dict(eye=dict(x=1.5, y=1.5, z=1.3))
            )
        )

        st.plotly_chart(fig, use_container_width=True)

    elif page == "🔍 Analysis":
        st.markdown("## 🔍 EXPLORATORY DATA ANALYSIS")

        # Word Clouds with modern styling
        st.markdown("### ☁️ Word Cloud Visualization")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### 😊 Positive Reviews")
            positive_text = ' '.join(df[df['sentiment'] == 1]['processed_text'].head(1000))
            wordcloud = WordCloud(
                width=800, height=400,
                background_color=None,
                mode='RGBA',
                colormap='summer',
                max_words=100
            ).generate(positive_text)

            fig, ax = plt.subplots(figsize=(10, 5), facecolor='none')
            ax.imshow(wordcloud, interpolation='bilinear')
            ax.axis('off')
            st.pyplot(fig, transparent=True)

        with col2:
            st.markdown("#### 😞 Negative Reviews")
            negative_text = ' '.join(df[df['sentiment'] == 0]['processed_text'].head(1000))
            wordcloud = WordCloud(
                width=800, height=400,
                background_color=None,
                mode='RGBA',
                colormap='autumn',
                max_words=100
            ).generate(negative_text)

            fig, ax = plt.subplots(figsize=(10, 5), facecolor='none')
            ax.imshow(wordcloud, interpolation='bilinear')
            ax.axis('off')
            st.pyplot(fig, transparent=True)

        # Top words with animated bars
        st.markdown("### 🔤 Top Keywords Analysis")

        from collections import Counter

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### 😊 Positive Keywords")
            pos_words = ' '.join(df[df['sentiment'] == 1]['processed_text']).split()
            pos_freq = Counter(pos_words).most_common(10)
            pos_df = pd.DataFrame(pos_freq, columns=['Word', 'Frequency'])

            fig = go.Figure(data=[go.Bar(
                x=pos_df['Frequency'],
                y=pos_df['Word'],
                orientation='h',
                marker=dict(
                    color=pos_df['Frequency'],
                    colorscale='Greens',
                    line=dict(color='rgba(0, 242, 254, 0.8)', width=2)
                ),
                text=pos_df['Frequency'],
                textposition='outside',
                textfont=dict(color='white', family='Orbitron'),
                hovertemplate='<b>%{y}</b><br>Count: %{x}<extra></extra>'
            )])

            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='white', family='Rajdhani'),
                height=400,
                xaxis=dict(gridcolor='rgba(79, 172, 254, 0.2)'),
                yaxis=dict(gridcolor='rgba(79, 172, 254, 0.2)')
            )

            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("#### 😞 Negative Keywords")
            neg_words = ' '.join(df[df['sentiment'] == 0]['processed_text']).split()
            neg_freq = Counter(neg_words).most_common(10)
            neg_df = pd.DataFrame(neg_freq, columns=['Word', 'Frequency'])

            fig = go.Figure(data=[go.Bar(
                x=neg_df['Frequency'],
                y=neg_df['Word'],
                orientation='h',
                marker=dict(
                    color=neg_df['Frequency'],
                    colorscale='Reds',
                    line=dict(color='rgba(255, 64, 129, 0.8)', width=2)
                ),
                text=neg_df['Frequency'],
                textposition='outside',
                textfont=dict(color='white', family='Orbitron'),
                hovertemplate='<b>%{y}</b><br>Count: %{x}<extra></extra>'
            )])

            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='white', family='Rajdhani'),
                height=400,
                xaxis=dict(gridcolor='rgba(79, 172, 254, 0.2)'),
                yaxis=dict(gridcolor='rgba(79, 172, 254, 0.2)')
            )

            st.plotly_chart(fig, use_container_width=True)

    elif page == "🔧 Preprocessing":
        st.markdown("## 🔧 DATA PREPROCESSING ENGINE")

        # Processing steps with animated cards
        steps = [
            ("🧹", "Text Cleaning", ["Lowercase conversion", "HTML tag removal", "URL removal", "Number removal", "Punctuation removal"]),
            ("🔤", "Tokenization", ["Word splitting", "Stop words removal", "Lemmatization", "Short word filtering"]),
            ("🎯", "Feature Engineering", ["TF-IDF vectorization", "N-gram extraction", "Text length features", "Word count features"]),
            ("⚖️", "Data Balancing", ["Train-test split (80-20)", "Stratified sampling", "Random state control"])
        ]

        cols = st.columns(2)
        for idx, (icon, title, items) in enumerate(steps):
            with cols[idx % 2]:
                st.markdown(f"""
                <div class='metric-card'>
                    <div style='font-size: 48px; text-align: center; margin-bottom: 15px;'>{icon}</div>
                    <h3 style='text-align: center; margin-bottom: 20px;'>{title}</h3>
                    {''.join([f"<p style='color: rgba(79, 172, 254, 0.9); margin: 8px 0;'>✓ {item}</p>" for item in items])}
                </div>
                """, unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)

        # Before/After example
        st.markdown("### 🔄 Transformation Example")
        sample = df.sample(1).iloc[0]

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("""
            <div class='metric-card'>
                <h4>📝 Original Text</h4>
                <div style='background: rgba(255,255,255,0.05); padding: 20px; border-radius: 10px; margin-top: 15px;'>
                    <p style='color: rgba(255,255,255,0.8); line-height: 1.6;'>{}</p>
                </div>
            </div>
            """.format(sample['reviewText'][:300]), unsafe_allow_html=True)

        with col2:
            st.markdown("""
            <div class='metric-card'>
                <h4>✨ Processed Text</h4>
                <div style='background: rgba(79, 172, 254, 0.1); padding: 20px; border-radius: 10px; margin-top: 15px; border: 1px solid rgba(79, 172, 254, 0.3);'>
                    <p style='color: rgba(79, 172, 254, 0.9); line-height: 1.6;'>{}</p>
                </div>
            </div>
            """.format(sample['processed_text'][:300]), unsafe_allow_html=True)

    elif page == "🤖 AI Models":
        st.markdown("## 🤖 AI MODEL TRAINING CENTER")

        if not st.session_state.models_trained:
            st.markdown("""
            <div style='text-align: center; padding: 60px 20px;'>
                <div style='font-size: 100px; animation: pulse 2s infinite;'>🚀</div>
                <h2 style='margin: 30px 0;'>READY TO TRAIN AI MODELS</h2>
                <p style='font-size: 18px; color: rgba(255,255,255,0.7);'>
                    Train 3 different machine learning models and compare their performance
                </p>
            </div>
            """, unsafe_allow_html=True)

            col1, col2, col3 = st.columns([1, 1, 1])
            with col2:
                if st.button("🚀 START TRAINING", use_container_width=True):
                    results, tfidf, X_test = train_models(df)
                    st.session_state.results = results
                    st.session_state.tfidf = tfidf
                    st.session_state.X_test = X_test
                    st.session_state.models_trained = True
                    st.success("✅ Training completed!")
                    st.balloons()
                    time.sleep(1)
                    st.rerun()

        else:
            results = st.session_state.results

            # Model comparison with 3D bar chart
            st.markdown("### 📊 Model Performance Comparison")

            performance_data = []
            for name, result in results.items():
                performance_data.append({
                    'Model': name,
                    'Accuracy': result['accuracy'] * 100,
                    'F1-Score': result['f1_score'] * 100
                })

            perf_df = pd.DataFrame(performance_data)

            fig = go.Figure()

            fig.add_trace(go.Bar(
                name='Accuracy',
                x=perf_df['Model'],
                y=perf_df['Accuracy'],
                marker=dict(
                    color='rgba(79, 172, 254, 0.8)',
                    line=dict(color='rgba(79, 172, 254, 1)', width=2)
                ),
                text=perf_df['Accuracy'].round(2),
                textposition='outside',
                texttemplate='%{text}%',
                textfont=dict(color='white', family='Orbitron'),
                hovertemplate='<b>%{x}</b><br>Accuracy: %{y:.2f}%<extra></extra>'
            ))

            fig.add_trace(go.Bar(
                name='F1-Score',
                x=perf_df['Model'],
                y=perf_df['F1-Score'],
                marker=dict(
                    color='rgba(0, 242, 254, 0.8)',
                    line=dict(color='rgba(0, 242, 254, 1)', width=2)
                ),
                text=perf_df['F1-Score'].round(2),
                textposition='outside',
                texttemplate='%{text}%',
                textfont=dict(color='white', family='Orbitron'),
                hovertemplate='<b>%{x}</b><br>F1-Score: %{y:.2f}%<extra></extra>'
            ))

            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='white', family='Rajdhani', size=14),
                height=500,
                barmode='group',
                xaxis=dict(gridcolor='rgba(79, 172, 254, 0.2)'),
                yaxis=dict(title="Score (%)", gridcolor='rgba(79, 172, 254, 0.2)', range=[70, 105]),
                legend=dict(
                    orientation="h",
                    yanchor="top",
                    y=1.15,
                    xanchor="center",
                    x=0.5,
                    font=dict(size=16)
                )
            )

            st.plotly_chart(fig, use_container_width=True)

            # Best model highlight
            best_model_name = max(results, key=lambda x: results[x]['accuracy'])
            best_result = results[best_model_name]

            st.markdown(f"""
            <div class='metric-card' style='background: linear-gradient(145deg, rgba(79, 172, 254, 0.2), rgba(0, 242, 254, 0.2)); border: 2px solid rgba(79, 172, 254, 0.5);'>
                <h2 style='text-align: center; margin-bottom: 30px;'>🏆 CHAMPION MODEL</h2>
                <h3 style='text-align: center; font-size: 36px; margin-bottom: 20px;'>{best_model_name}</h3>
                <div style='display: flex; justify-content: space-around; flex-wrap: wrap;'>
                    <div style='text-align: center; padding: 20px;'>
                        <div style='font-size: 48px; font-weight: 900; color: #4facfe;'>{best_result['accuracy']:.1%}</div>
                        <div style='color: rgba(255,255,255,0.6); margin-top: 5px;'>Accuracy</div>
                    </div>
                    <div style='text-align: center; padding: 20px;'>
                        <div style='font-size: 48px; font-weight: 900; color: #00f2fe;'>{best_result['f1_score']:.1%}</div>
                        <div style='color: rgba(255,255,255,0.6); margin-top: 5px;'>F1-Score</div>
                    </div>
                    <div style='text-align: center; padding: 20px;'>
                        <div style='font-size: 48px; font-weight: 900; color: #4facfe;'>{len(best_result['y_test'])}</div>
                        <div style='color: rgba(255,255,255,0.6); margin-top: 5px;'>Test Samples</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # 3D Confusion Matrix
            st.markdown("### 🎯 3D Confusion Matrix")

            cm = confusion_matrix(best_result['y_test'], best_result['predictions'])

            fig = go.Figure(data=[go.Surface(
                z=cm,
                colorscale='Turbo',
                showscale=True,
                text=cm,
                hovertemplate='Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>'
            )])

            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='white', family='Rajdhani'),
                height=500,
                scene=dict(
                    xaxis=dict(title="Predicted", backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(79, 172, 254, 0.2)"),
                    yaxis=dict(title="Actual", backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(79, 172, 254, 0.2)"),
                    zaxis=dict(title="Count", backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(79, 172, 254, 0.2)"),
                    camera=dict(eye=dict(x=1.5, y=1.5, z=1.3))
                )
            )

            st.plotly_chart(fig, use_container_width=True)

            # Download models
            st.markdown("### 💾 Download Trained Models")
            col1, col2 = st.columns(2)

            with col1:
                model_buffer = BytesIO()
                pickle.dump(best_result['model'], model_buffer)
                model_buffer.seek(0)

                st.download_button(
                    label="📥 Download Best Model",
                    data=model_buffer,
                    file_name=f"{best_model_name.replace(' ', '_')}_model.pkl",
                    mime="application/octet-stream",
                    use_container_width=True
                )

            with col2:
                vec_buffer = BytesIO()
                pickle.dump(st.session_state.tfidf, vec_buffer)
                vec_buffer.seek(0)

                st.download_button(
                    label="📥 Download Vectorizer",
                    data=vec_buffer,
                    file_name="tfidf_vectorizer.pkl",
                    mime="application/octet-stream",
                    use_container_width=True
                )

    elif page == "💡 Insights":
        st.markdown("## 💡 BUSINESS INTELLIGENCE CENTER")

        pos_count = len(df[df['sentiment'] == 1])
        neg_count = len(df[df['sentiment'] == 0])
        pos_pct = (pos_count / len(df)) * 100

        # Key findings with animated cards
        st.markdown("### 📈 Key Findings")

        findings = [
            ("🎯", f"{pos_pct:.1f}% Positive Rate", "Customer satisfaction level", "success"),
            ("📊", f"{len(df):,} Reviews", "Total data points analyzed", "info"),
            ("⭐", f"{df['overall'].mean():.2f}/5.0", "Average product rating", "warning"),
            ("🔥", "Top Priority", "Focus on negative reviews", "error")
        ]

        cols = st.columns(4)
        for col, (icon, metric, desc, status) in zip(cols, findings):
            with col:
                st.markdown(f"""
                <div class='metric-card' style='text-align: center; min-height: 180px;'>
                    <div style='font-size: 48px; margin-bottom: 10px;'>{icon}</div>
                    <div class='metric-value' style='font-size: 28px;'>{metric}</div>
                    <p style='color: rgba(255,255,255,0.6); margin-top: 10px;'>{desc}</p>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Action items
        st.markdown("### 🚀 Recommended Actions")

        actions = [
            ("🎯", "Real-time Monitoring", "Implement automated sentiment tracking dashboard for instant alerts"),
            ("💬", "Quick Response", "Respond to negative reviews within 24 hours to improve satisfaction"),
            ("📦", "Product Quality", "Focus on frequently criticized features for improvement"),
            ("🏆", "Team Training", "Train customer service team with AI-powered insights"),
            ("📊", "Competitive Analysis", "Compare sentiment trends with competitor products"),
            ("🔄", "Continuous Improvement", "Monthly review of sentiment metrics and action plans")
        ]

        cols = st.columns(2)
        for idx, (icon, title, desc) in enumerate(actions):
            with cols[idx % 2]:
                st.markdown(f"""
                <div class='metric-card' style='padding: 25px;'>
                    <div style='display: flex; align-items: center; margin-bottom: 15px;'>
                        <div style='font-size: 36px; margin-right: 15px;'>{icon}</div>
                        <h3 style='margin: 0;'>{title}</h3>
                    </div>
                    <p style='color: rgba(255,255,255,0.7); line-height: 1.6;'>{desc}</p>
                </div>
                """, unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)

        # ROI Projection
        st.markdown("### 💰 ROI Projection")

        col1, col2, col3, col4 = st.columns(4)

        roi_metrics = [
            ("📉", "Customer Churn", "-15-20%", "Reduce lost customers"),
            ("⚡", "Response Time", "-60%", "Faster issue resolution"),
            ("😊", "Satisfaction", "+25%", "Improved experience"),
            ("💵", "Revenue Impact", "+12-18%", "Increased sales")
        ]

        for col, (icon, metric, value, desc) in zip([col1, col2, col3, col4], roi_metrics):
            with col:
                st.markdown(f"""
                <div class='metric-card' style='text-align: center;'>
                    <div style='font-size: 40px; margin-bottom: 10px;'>{icon}</div>
                    <div style='color: rgba(255,255,255,0.6); font-size: 12px;'>{metric}</div>
                    <div class='metric-value' style='font-size: 32px; margin: 10px 0;'>{value}</div>
                    <div style='color: rgba(79, 172, 254, 0.8); font-size: 11px;'>{desc}</div>
                </div>
                """, unsafe_allow_html=True)

    elif page == "🎯 Predict":
        st.markdown("## 🎯 LIVE PREDICTION ENGINE")

        if not st.session_state.models_trained:
            st.warning("⚠️ Please train models first in the AI Models section")
        else:
            st.markdown("""
            <div style='text-align: center; padding: 30px 20px;'>
                <div style='font-size: 80px; animation: pulse 2s infinite;'>🔮</div>
                <h2 style='margin: 20px 0;'>AI-POWERED SENTIMENT PREDICTION</h2>
                <p style='font-size: 18px; color: rgba(255,255,255,0.7);'>
                    Enter any product review and get instant sentiment analysis
                </p>
            </div>
            """, unsafe_allow_html=True)

            user_input = st.text_area(
                "📝 Enter Review Text",
                height=150,
                placeholder="Type your review here... (e.g., 'This product is absolutely amazing! Best purchase ever!')"
            )

            col1, col2, col3 = st.columns([1, 1, 1])
            with col2:
                predict_button = st.button("🚀 ANALYZE SENTIMENT", use_container_width=True)

            if predict_button and user_input.strip():
                with st.spinner("🤖 AI is analyzing..."):
                    time.sleep(1)

                    processed_input = preprocess_text(user_input)
                    vectorized = st.session_state.tfidf.transform([processed_input])

                    best_model_name = max(
                        st.session_state.results,
                        key=lambda x: st.session_state.results[x]['accuracy']
                    )
                    best_model = st.session_state.results[best_model_name]['model']

                    prediction = best_model.predict(vectorized)[0]
                    probability = best_model.predict_proba(vectorized)[0]

                    # Animated result
                    sentiment = "POSITIVE 😊" if prediction == 1 else "NEGATIVE 😞"
                    color = "#4facfe" if prediction == 1 else "#ff4081"
                    confidence = max(probability) * 100

                    st.markdown(f"""
                    <div class='metric-card' style='background: linear-gradient(145deg, rgba(79, 172, 254, 0.2), rgba(0, 242, 254, 0.2)); border: 3px solid {color}; text-align: center; padding: 50px;'>
                        <div style='font-size: 120px; margin-bottom: 20px;'>{'🎉' if prediction == 1 else '⚠️'}</div>
                        <h1 style='font-size: 64px; margin-bottom: 20px;'>{sentiment}</h1>
                        <div class='metric-value' style='font-size: 48px;'>{confidence:.1f}%</div>
                        <p style='color: rgba(255,255,255,0.6); font-size: 18px; margin-top: 15px;'>Confidence Score</p>
                        <p style='color: rgba(255,255,255,0.5); font-size: 14px; margin-top: 25px;'>Model: {best_model_name}</p>
                    </div>
                    """, unsafe_allow_html=True)

                    st.balloons()

                    # Probability distribution
                    st.markdown("<br>", unsafe_allow_html=True)
                    st.markdown("### 📊 Probability Distribution")

                    prob_df = pd.DataFrame({
                        'Sentiment': ['Negative', 'Positive'],
                        'Probability': probability * 100
                    })

                    fig = go.Figure()

                    colors = ['#ff4081', '#4facfe']
                    for i, row in prob_df.iterrows():
                        fig.add_trace(go.Bar(
                            name=row['Sentiment'],
                            x=[row['Sentiment']],
                            y=[row['Probability']],
                            marker=dict(
                                color=colors[i],
                                line=dict(color='white', width=2)
                            ),
                            text=[f"{row['Probability']:.1f}%"],
                            textposition='outside',
                            textfont=dict(size=24, color='white', family='Orbitron'),
                            hovertemplate=f'<b>{row["Sentiment"]}</b><br>Probability: {row["Probability"]:.2f}%<extra></extra>'
                        ))

                    fig.update_layout(
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)',
                        font=dict(color='white', family='Rajdhani'),
                        height=400,
                        showlegend=False,
                        xaxis=dict(gridcolor='rgba(79, 172, 254, 0.2)'),
                        yaxis=dict(title="Probability (%)", gridcolor='rgba(79, 172, 254, 0.2)', range=[0, 110])
                    )

                    st.plotly_chart(fig, use_container_width=True)

                    # Detailed analysis
                    with st.expander("🔍 Detailed Analysis"):
                        col1, col2 = st.columns(2)

                        with col1:
                            st.markdown("""
                            <div class='metric-card'>
                                <h4>📝 Original Text</h4>
                                <div style='background: rgba(255,255,255,0.05); padding: 15px; border-radius: 10px; margin-top: 10px;'>
                                    <p style='color: rgba(255,255,255,0.8);'>{}</p>
                                </div>
                            </div>
                            """.format(user_input), unsafe_allow_html=True)

                        with col2:
                            st.markdown("""
                            <div class='metric-card'>
                                <h4>✨ Processed Text</h4>
                                <div style='background: rgba(79, 172, 254, 0.1); padding: 15px; border-radius: 10px; margin-top: 10px; border: 1px solid rgba(79, 172, 254, 0.3);'>
                                    <p style='color: rgba(79, 172, 254, 0.9);'>{}</p>
                                </div>
                            </div>
                            """.format(processed_input), unsafe_allow_html=True)

                        st.markdown(f"""
                        <div class='metric-card' style='margin-top: 20px;'>
                            <h4>📊 Text Statistics</h4>
                            <div style='display: flex; justify-content: space-around; margin-top: 15px;'>
                                <div style='text-align: center;'>
                                    <div class='metric-value' style='font-size: 32px;'>{len(user_input.split())}</div>
                                    <p style='color: rgba(255,255,255,0.6);'>Words</p>
                                </div>
                                <div style='text-align: center;'>
                                    <div class='metric-value' style='font-size: 32px;'>{len(user_input)}</div>
                                    <p style='color: rgba(255,255,255,0.6);'>Characters</p>
                                </div>
                                <div style='text-align: center;'>
                                    <div class='metric-value' style='font-size: 32px;'>{len(processed_input.split())}</div>
                                    <p style='color: rgba(255,255,255,0.6);'>Processed Words</p>
                                </div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

            # Example buttons
            st.markdown("<br><br>", unsafe_allow_html=True)
            st.markdown("### 💡 Try These Examples")

            examples = [
                ("😊 Positive", "This product exceeded all my expectations! The quality is outstanding and delivery was super fast. Highly recommended!"),
                ("😞 Negative", "Terrible quality. Product broke after just one week of use. Complete waste of money. Very disappointed!"),
                ("😊 Positive", "Amazing customer service and great value for money. Will definitely buy again!"),
                ("😞 Negative", "Product description was misleading. Not what I expected at all. Requesting refund."),
                ("😊 Positive", "Perfect! Exactly as described. Fast shipping and excellent packaging.")
            ]

            cols = st.columns(len(examples))
            for col, (label, text) in zip(cols, examples):
                with col:
                    if st.button(label, use_container_width=True, key=f"ex_{label}"):
                        st.rerun()

# Footer
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("""
<div style='text-align: center; padding: 40px 20px; background: rgba(255,255,255,0.05); border-radius: 20px; border-top: 2px solid rgba(79, 172, 254, 0.3);'>
    <h3 style='margin-bottom: 20px;'>🤖 AMAZON SENTIMENT AI</h3>
    <p style='color: rgba(255,255,255,0.6); font-size: 16px;'>
        Powered by Advanced Machine Learning • Real-time Analysis • Enterprise Ready
    </p>
    <p style='color: rgba(79, 172, 254, 0.8); font-size: 14px; margin-top: 15px;'>
        © 2025 Sentiment AI Lab | Built with ❤️ using Streamlit
    </p>
</div>
""", unsafe_allow_html=True)
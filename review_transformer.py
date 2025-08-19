import streamlit as st
from sqlalchemy import create_engine, text
from passlib.hash import bcrypt
import os
import boto3
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# -------------------
# RDS connection
db_user = "admin"
db_password = "Swathydata12"
db_host = "database-1.cb286oi68ugz.eu-north-1.rds.amazonaws.com"
db_name = "review_db"

engine = create_engine(
    f"mysql+pymysql://{db_user}:{db_password}@{db_host}/{db_name}?ssl_disabled=true"
)

# -------------------
# S3 download
bucket_name = "mmac-models"
model_prefix = "distilbert/"
local_model_dir = "distilbert/"

os.makedirs(local_model_dir, exist_ok=True)

def download_from_s3():
    s3 = boto3.client("s3")
    files = [
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.txt",
        "special_tokens_map.json",
    ]
    for f in files:
        local_path = os.path.join(local_model_dir, f)
        if not os.path.exists(local_path):  # Avoid re-downloading
            s3.download_file(bucket_name, model_prefix + f, local_path)

# -------------------
# Load Transformer model + tokenizer
@st.cache_resource
def load_model():
    download_from_s3()
    tokenizer = AutoTokenizer.from_pretrained(local_model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(local_model_dir)
    return tokenizer, model

tokenizer, transformer_model = load_model()

label_map = {0: "Politics", 1: "Sports", 2: "Business", 3: "Tech"}

# -------------------
# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Login", "Project Introduction", "Predict Title", "My Introduction"])

# -------------------
# Login Page
if page == "Login":
    st.title("User Login")

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if username and password:
            with engine.connect() as conn:
                query = text("SELECT username, password_hash FROM users WHERE username=:u")
                result = conn.execute(query, {"u": username}).fetchone()
                if result:
                    stored_user, stored_hashed = result
                    if bcrypt.verify(password, stored_hashed):
                        st.success(f"Welcome, {stored_user}!")
                    else:
                        st.error("Invalid password")
                else:
                    st.error("Username not found")
        else:
            st.warning("Please enter username and password")

    if st.button("Register"):
        if username and password:
            hashed = bcrypt.hash(password)
            with engine.begin() as conn:
                try:
                    query = text("INSERT INTO users (username, password_hash) VALUES (:u, :p)")
                    conn.execute(query, {"u": username, "p": hashed})
                    st.success("User registered successfully!")
                except Exception as e:
                    st.error(f"Error: {e}")
        else:
            st.warning("Enter username and password")

# -------------------
# Project Introduction
if page == "Project Introduction":
    st.title("Project Introduction")
    st.write("""
    **Transformer News Classification**

    This app classifies news titles using a **DistilBERT Transformer model**.
    """)

# -------------------
# My Introduction
if page == "My Introduction":
    st.title("About Me")
    st.write("Name: Swathy V.")

# -------------------
# Prediction Page
if page == "Predict Title":
    st.title("Predict News Category")
    user_input = st.text_area("Enter news title:")

    if st.button("Predict"):
        if user_input.strip() != "":
            inputs = tokenizer(user_input, return_tensors="pt", padding=True, truncation=True, max_length=128)
            with torch.no_grad():
                outputs = transformer_model(**inputs)
                pred_num = int(torch.argmax(outputs.logits, dim=1).item())
                predicted_label = label_map[pred_num]

            st.success(f"Transformer Model Prediction: {predicted_label}")
        else:
            st.warning("Please enter a news title to predict")

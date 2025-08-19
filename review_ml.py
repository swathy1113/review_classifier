import streamlit as st
import joblib
from sqlalchemy import create_engine, text
from passlib.hash import bcrypt
import os
import boto3

# -------------------
# RDS connection
db_user = "admin"
db_password = "Swathydata12"
db_host = "database-1.cb286oi68ugz.eu-north-1.rds.amazonaws.com"
db_name = "review_db"
engine = create_engine(f"mysql+pymysql://{db_user}:{db_password}@{db_host}/{db_name}?ssl_disabled=true")

# -------------------
# S3 download
s3 = boto3.client('s3')
bucket_name = "mmac-models"

def download_from_s3(bucket_name, s3_key, local_path):
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    s3.download_file(bucket_name, s3_key, local_path)

def download_folder(bucket_name, s3_folder, local_dir):
    paginator = s3.get_paginator('list_objects_v2')
    for page in paginator.paginate(Bucket=bucket_name, Prefix=s3_folder):
        if 'Contents' in page:
            for obj in page['Contents']:
                key = obj['Key']
                if key.endswith('/'):
                    continue
                local_path = os.path.join(local_dir, os.path.relpath(key, s3_folder))
                os.makedirs(os.path.dirname(local_path), exist_ok=True)
                s3.download_file(bucket_name, key, local_path)

# Download ML model
download_folder(bucket_name, "logreg_tfidf/", "logreg_tfidf/")

# Load ML model
ml_model = joblib.load("logreg_tfidf/logistic_regression_model.pkl")
ml_vectorizer = joblib.load("logreg_tfidf/tfidf_vectorizer.pkl")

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
**ML News Classification**

This app classifies news titles using a **Logistic Regression model with TFIDF features**.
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
            X_new = ml_vectorizer.transform([user_input])
            predicted_number = ml_model.predict(X_new)
            predicted_label = label_map[predicted_number[0]]
            st.success(f"ML Model Prediction: {predicted_label}")
        else:
            st.warning("Please enter a news title to predict")

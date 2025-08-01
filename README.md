# 📄 CV Matching Platform

An AI-powered web application built with **Streamlit**, **MySQL**, and **Transformers** to help match candidate CVs with job offers.

## 🚀 Features

- 👤 User authentication (admin/candidate)
- 📄 CV upload and parsing (PDF & DOCX)
- 💼 Job posting and candidate applications
- 🧠 AI-based CV/job matching using:
  - Sentence Transformers
  - KeyBERT keyword extraction
  - TF-IDF + BERT + phrase similarity scoring
- 🔐 Secure password hashing (bcrypt)

## 🛠️ Technologies Used

- `Streamlit` for frontend and routing
- `MySQL` for data storage
- `sentence-transformers` for semantic matching
- `keybert`, `nltk`, `scikit-learn` for NLP
- `bcrypt` for password hashing

## 📦 Setup Instructions

1. **Clone the repo**
```bash
git clone https://github.com/hidayahanafi/cv-matching-platform.git
cd cv-matching-platform

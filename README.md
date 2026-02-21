FakeProof – Legal Evidence Detection System
Project Overview

AI-based backend system that detects forged or manipulated legal documents.

Tech Stack

Python

Flask

Scikit-learn

OCR (if used)

Pickle model

Project Structure
nayaykaro/
│
├── app/
├── detectors/
├── uploads/
├── vectorizer.pkl
├── requirements.txt
└── main.py (or app.py)
How To Run This Backend
Step 1: Clone the Repository
git clone https://github.com/Vaishnavid52/FakeProof-Legal-Evidence-System.git
cd FakeProof-Legal-Evidence-System
Step 2: Create Virtual Environment
python -m venv venv
venv\Scripts\activate
Step 3: Install Dependencies
pip install -r requirements.txt

(If you don’t have requirements.txt yet, create it by running:)

pip freeze > requirements.txt
Step 4: Run the Server
python app.py

Server runs on:

http://127.0.0.1:5000
Model Files

Ensure:

vectorizer.pkl is present

any trained model file is included

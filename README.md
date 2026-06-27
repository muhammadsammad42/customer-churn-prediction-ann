# Customer Churn Prediction App

A Streamlit web application that predicts the probability of customer churn using a trained deep learning model.

## Features
- Interactive customer input form
- Churn risk prediction in real time
- Clean and modern Streamlit UI

## Project Files
- app.py: Main Streamlit application
- model.h5: Trained neural network model
- label_encoder_gender.pkl: Gender label encoder
- onehot_encoder_geo.pkl: Geography one-hot encoder
- scaler.pkl: Feature scaler
- requirements.txt: Python dependencies

## Local Setup

1. Create and activate a virtual environment
   ```bash
   python -m venv venv
   source venv/bin/activate
   ```
   On Windows:
   ```bash
   venv\Scripts\activate
   ```

2. Install dependencies
   ```bash
   pip install -r requirements.txt
   ```

3. Run the app
   ```bash
   streamlit run app.py
   ```

## Live Deployment

The app is live on Streamlit Cloud:

https://customer-churn-predictor-ann.streamlit.app/

## Deploy on Streamlit Cloud

1. Push this project to GitHub.
2. Open Streamlit Cloud.
3. Click "New app".
4. Select your GitHub repository.
5. Choose the branch and set the main file path to:
   ```text
   app.py
   ```
6. Click "Deploy".

## Notes
- Streamlit Cloud will install dependencies from requirements.txt automatically.
- Make sure the model and encoder files are included in the repository.

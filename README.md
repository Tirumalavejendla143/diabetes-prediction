# Diabetes Prediction Using Machine Learning

A machine learning project that predicts diabetes outcomes using three classification algorithms, with a Flask backend and an HTML, CSS, and JavaScript frontend.

## Features

- Data preprocessing and cleaning
- Missing-value handling using SimpleImputer
- Feature standardization using StandardScaler
- Three ML classification models:
  - Gaussian Naive Bayes
  - Random Forest
  - K-Nearest Neighbors (KNN)
- Flask REST API for predictions
- Web-based user interface
- Comparison of model predictions

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib
- Scikit-learn
- Flask and Flask-CORS
- Joblib
- HTML, CSS and JavaScript

## Project Structure

```text
diabetes-prediction/
├── app.py
├── diabetes.py
├── pima-data.csv
├── requirements.txt
├── index.html
├── style.css
├── script.js
└── models/
    └── diabetes_models.pkl
```

The `models/` folder is generated when the training script runs.

## Installation and Setup

1. Clone the repository:

```bash
git clone https://github.com/Tirumalavejendla143/diabetes-prediction.git
```

2. Open the project directory:

```bash
cd diabetes-prediction
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Train the models and save the preprocessing objects:

```bash
python diabetes.py
```

5. Start the Flask backend:

```bash
python app.py
```

6. Open `index.html` in your browser while the Flask server is running.

## Machine Learning Workflow

1. Load the Pima Indians Diabetes dataset.
2. Explore and preprocess the data.
3. Split the data into training and testing sets.
4. Handle invalid zero measurements using mean imputation.
5. Standardize the input features.
6. Train Naive Bayes, Random Forest and KNN models.
7. Evaluate model performance.
8. Save the trained models and preprocessing objects.
9. Use Flask to receive input and return predictions to the frontend.

## API Endpoint

**POST** `/predict`

The API accepts eight numerical input features and returns predictions from all three models.

## Disclaimer

This project is developed for educational purposes. Its predictions are not medically validated and must not be used for medical diagnosis or treatment decisions.

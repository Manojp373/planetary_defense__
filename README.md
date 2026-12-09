# ☄️ Planetary Defense System

An ML-based application for **Potentially Hazardous Asteroid (PHA) Classification** and **Asteroid Diameter Prediction**, using NASA asteroid data.

## 📌 Project Overview

The Planetary Defense System is a machine learning project designed to analyze asteroid characteristics and predict their potential hazard classification and estimated diameter.

The application uses asteroid orbital parameters and physical properties to perform two types of predictions:

1. **PHA Classification:** Predicts whether an asteroid is classified as a Potentially Hazardous Asteroid (PHA) or a Non-Potentially Hazardous Asteroid.
2. **Diameter Prediction:** Estimates the diameter of an asteroid based on its physical and orbital characteristics.

The project provides an interactive web interface developed using Streamlit.

## 🎯 Project Objectives

- Analyze asteroid data obtained from NASA.
- Perform data cleaning and preprocessing.
- Explore asteroid characteristics through Exploratory Data Analysis (EDA).
- Develop machine learning models for classification and regression.
- Predict PHA status using classification algorithms.
- Estimate asteroid diameter using regression algorithms.
- Deploy an interactive application for real-time predictions.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Model Serialization | Joblib |
| Web Application | Streamlit |
| Version Control | Git, GitHub |
| Large Model Storage | Git Large File Storage (Git LFS) |

## 📂 Project Structure

```text
Planetary_Defense/
│
├── DATA/
│   └── pha_dataset.csv
│
├── CLEANED_DATA/
│   └── cleaned_asteroid_data.csv
│
├── MODELS/
│   ├── random_forest_model.pkl
│   ├── random_forest_regressor.pkl
│   ├── class_features.pkl
│   ├── class_imputer.pkl
│   ├── class_scaler.pkl
│   ├── label_encoder.pkl
│   ├── reg_features.pkl
│   ├── reg_imputer.pkl
│   └── reg_scaler.pkl
│
├── 01_DATA_CLEANING.ipynb
├── 02_DATA_PREPROCESSING.ipynb
├── 03_CLASSIFICATION_MODEL.ipynb
├── 04_REGRESSION_MODEL.ipynb
│
├── app.py
├── requirements.txt
└── README.md
```

## 📊 Dataset

The project uses NASA asteroid data containing information about asteroid physical properties and orbital characteristics.

Some important features include:

| Feature | Description |
|---|---|
| `neo` | Near-Earth Object indicator |
| `H` | Absolute Magnitude |
| `albedo` | Asteroid reflectivity |
| `diameter` | Asteroid diameter |
| `e` | Orbital eccentricity |
| `a` | Semi-major axis |
| `q` | Perihelion distance |
| `i` | Orbital inclination |
| `moid` | Minimum Orbit Intersection Distance |
| `pha` | Potentially Hazardous Asteroid indicator |
| `class` | Asteroid orbital class |

**Target Variables:**

- Classification target: `pha`
- Regression target: `diameter`

## 🔍 Project Workflow

### 1. Data Cleaning

- Loaded the original NASA asteroid dataset.
- Checked missing values and duplicate records.
- Removed unnecessary columns.
- Handled missing values and invalid records.
- Converted data into suitable formats.
- Saved the cleaned dataset.

### 2. Data Preprocessing

- Separated classification and regression datasets.
- Performed train-test splitting.
- Handled missing feature values using imputation.
- Applied label encoding and one-hot encoding.
- Applied feature scaling.
- Saved preprocessing objects for application use.

### 3. PHA Classification

Developed machine learning classification models to predict whether an asteroid is potentially hazardous.

Models explored:
- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

The classification model uses asteroid characteristics to predict:

- `Y` – Potentially Hazardous Asteroid
- `N` – Non-Potentially Hazardous Asteroid

### 4. Asteroid Diameter Prediction

Developed a regression model to estimate asteroid diameter using asteroid physical and orbital parameters.

- Random Forest Regressor
- Regression preprocessing pipeline
- Diameter prediction using trained model

## 🖥️ Application Features

The Streamlit application provides two prediction modules:

**1. PHA Classification**
- Enter asteroid parameters.
- Select asteroid class.
- Predict whether the asteroid is potentially hazardous.
- View the prediction result.

**2. Diameter Prediction**
- Enter asteroid physical and orbital parameters.
- Select asteroid class.
- Predict the estimated asteroid diameter.
- View the predicted diameter.

## ⚙️ Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/Manojp373/planetary_defense__.git
```

### Step 2: Navigate to the Project Directory

```bash
cd planetary_defense__
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Install Git LFS

The trained machine learning model files are large, so Git LFS is used to store them.

```bash
git lfs install
git lfs pull
```

### Step 5: Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📦 Requirements

The project uses the following Python libraries:

- streamlit
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- joblib

Install all dependencies using:

```bash
pip install -r requirements.txt
```

## 🚀 Deployment

The application can be deployed using **Streamlit Community Cloud**.

General deployment steps:

1. Push the project to GitHub.
2. Open Streamlit Community Cloud.
3. Connect your GitHub account.
4. Select the Planetary Defense repository.
5. Select the `app.py` file.
6. Deploy the application.

Ensure that the required model files are available to the deployed application.

## ⚠️ Disclaimer

This project is developed for educational and research purposes.

The PHA classification predicts an asteroid's potential hazard category based on the available dataset. It does not predict an imminent collision, calculate the probability of an asteroid impact, or replace official NASA assessments.

Diameter predictions are machine learning estimates and should not be treated as exact scientific measurements.



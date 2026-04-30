# 🌱 Crop Prediction Web App

A Flask-based web application that predicts the most suitable crop to plant based on soil nutrient levels and environmental conditions. 

The prediction is powered by a **Random Forest Classifier** trained on agricultural data, taking into account features like Nitrogen, Phosphorus, Potassium (which are engineered into a general `soil_type`), temperature, humidity, pH, and rainfall.

---

## 📁 Project Structure

```text
crop_prediction/
├── dataset/              # Raw training dataset (Crop_recommendation.csv)
├── model/                # ML pipeline and saved models
│   ├── train_model.py    # Script to clean data, engineer features, and train the Random Forest
│   ├── crop_model.pkl    # Serialized Random Forest model
│   ├── scaler.pkl        # StandardScaler fitted on training features
│   ├── encoder.pkl       # LabelEncoder for the target crop classes
│   └── soil_type_encoder.pkl # LabelEncoder for the engineered soil_type feature
├── app/                  # Flask web application package
│   ├── __init__.py       # App factory / initialization
│   ├── routes.py         # URL routes & view logic
│   ├── templates/        # HTML templates (Jinja2)
│   └── static/           # CSS, JS, images
├── requirements.txt      # Python dependencies
└── run.py                # Dev server entry point
```

---

## 🚀 How to Run Locally

### 1. Install Dependencies
Ensure you have Python installed. Install the required libraries using `pip`:
```bash
pip install -r requirements.txt
```

### 2. Train the Machine Learning Model
Before starting the web app, you need to generate the trained model files. Make sure `Crop_recommendation.csv` is inside the `dataset/` folder, then run:
```bash
python model/train_model.py
```
*This will clean the data, train a RandomForestClassifier, and save the resulting `.pkl` files into the `model/` directory.*

### 3. Start the Web App
Run the Flask development server:
```bash
python run.py
```
The application will be accessible at `http://localhost:5000` (or whichever port Flask assigns).

---

## 🧪 Machine Learning Details
- **Algorithm**: Random Forest Classifier (`n_estimators=200`)
- **Accuracy**: ~97.7% on the test split
- **Feature Engineering**: Derives `soil_type` (Sandy, Loamy, Clay) from the average of N, P, and K values.
- **Features**: `soil_type`, `temperature`, `humidity`, `rainfall`, `ph`
- **Target**: 22 different crop categories (e.g., rice, maize, apple, coffee)

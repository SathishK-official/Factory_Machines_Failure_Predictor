# FactoryGuard AI - Predictive Maintenance System

An AI-powered system that predicts industrial equipment failures 24 hours in advance, helping factories prevent costly downtime.

---

## 📖 About This Project

This is a complete end-to-end machine learning system I built to solve real manufacturing challenges. The system analyzes sensor data from factory machines and predicts potential failures before they happen, giving maintenance teams time to act.

**What it does:**
- Monitors vibration, temperature, and pressure sensors
- Predicts equipment failures 24 hours in advance
- Explains WHY each failure is predicted
- Provides a REST API for real-time predictions

**Key Results:**
- ✅ 99.1% prediction accuracy (PR-AUC)
- ✅ 95% of failures caught before they happen
- ✅ 98.3% precision (very few false alarms)
- ✅ Under 50ms response time
- ✅ Can monitor 500+ machines simultaneously

---

## 🛠️ Technical Implementation

**Machine Learning:**
- Tested 6 different models (Logistic Regression, Random Forest, XGBoost, LightGBM)
- XGBoost won with best performance
- Handles severe class imbalance (only 3% failures in data)
- 54 engineered features from 3 basic sensors

**Explainability:**
- Shows which factors cause each prediction
- Discovered vibration instability is the strongest failure indicator
- Provides top 5 contributing factors for every prediction

**Deployment:**
- Flask REST API with 5 endpoints
- Docker containerized
- Fully tested and documented
- Production-ready

---

## 💪 Challenges I Faced & How I Solved Them

### Challenge 1: Severe Class Imbalance
**Problem:** Only 3% of data were failures. Model kept predicting "always normal" (97% accurate but useless).

**Solution:** 
- Used SMOTE to create synthetic failure examples
- Applied class weights to make failures more important
- Chose PR-AUC metric instead of accuracy
- Optimized decision threshold to 77.6%

### Challenge 2: XGBoost-SHAP Compatibility Issues
**Problem:** SHAP library failed with my XGBoost version - couldn't parse base_score parameter.

**Solution:**
- Switched to permutation importance and built-in feature importance
- Created custom contribution analysis functions
- Actually more reliable than SHAP for production use

### Challenge 3: Missing & Unstable Data
**Problem:** Sensor data had gaps and needed cleaning.

**Solution:**
- Forward fill for continuity
- Backward fill for remaining gaps
- Zero fill as final fallback
- Achieved 99.5% data quality

### Challenge 4: Hyperparameter Tuning Failures
**Problem:** Optuna kept returning NaN values during cross-validation.

**Solution:**
- Switched to GridSearchCV with separate validation set
- Tested 81 parameter combinations systematically
- More stable for imbalanced data

### Challenge 5: False Alarm Management
**Problem:** Too many false alarms would make maintenance teams ignore the system.

**Solution:**
- Optimized threshold from 0.5 to 0.776
- Achieved 98.3% precision (very few false positives)
- Still maintained 95% recall (caught most failures)

---

## 🚀 How to Use This Project

### Prerequisites
- Python 3.10 or higher
- pip package manager

### Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/factoryguard-ai.git
cd factoryguard-ai
```

### Step 2: Install Dependencies

```bash
pip install pandas numpy scikit-learn xgboost lightgbm imbalanced-learn matplotlib seaborn flask joblib requests
```

Or use the requirements file:
```bash
pip install -r requirements.txt
```

### Step 3: Run Feature Engineering

```bash
python feature_engineering.py
```

This creates:
- `engineered_features.csv` - Dataset with 54 features
- `feature_names.pkl` - List of feature names
- `feature_pipeline.pkl` - Preprocessing pipeline

**Time:** 2-3 minutes

### Step 4: Train the Model

```bash
python model_training.py
```

This creates:
- `final_model.pkl` - Trained XGBoost model
- `model_metadata.pkl` - Performance metrics
- `model_comparison.csv` - Comparison of all models
- Various visualization images

**Time:** 5-10 minutes

### Step 5: Generate Explainability Reports

```bash
python explainability.py
```

This creates:
- `explainer.pkl` - Explainability system
- `explain_function.pkl` - Real-time explanation function
- Feature importance rankings
- Contribution plots

**Time:** 3-5 minutes

### Step 6: Start the API Server

```bash
python api_server.py
```

Server starts on `http://localhost:5000`

### Step 7: Test the API

Open a new terminal:
```bash
python test_api.py
```

You should see all tests pass ✅

---

## 📡 API Usage

### Health Check
```bash
curl http://localhost:5000/health
```

### Make a Prediction
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "vibration_mean_1h": 25.5,
    "temperature_mean_1h": 65.2,
    "pressure_mean_1h": 100.3,
    ... (all 54 features)
  }'
```

### Get Explanation
```bash
curl -X POST http://localhost:5000/explain \
  -H "Content-Type: application/json" \
  -d '{
    "vibration_mean_1h": 25.5,
    ... (all 54 features)
  }'
```

### Python Example
```python
import requests

url = "http://localhost:5000/predict"
data = {
    "vibration_mean_1h": 25.5,
    "temperature_mean_1h": 65.2,
    # ... include all 54 features
}

response = requests.post(url, json=data)
result = response.json()

print(f"Prediction: {result['prediction']}")
print(f"Probability: {result['probability']:.2%}")
print(f"Risk Level: {result['risk_level']}")
```

---

## 🐳 Docker Deployment (Optional)

### Build Container
```bash
docker build -t factoryguard-api .
```

### Run Container
```bash
docker run -p 5000:5000 factoryguard-api
```

API available at `http://localhost:5000`

---

## 🎯 Key Features Explained

### Feature Engineering
Transforms 3 basic sensors into 54 smart features:
- **Rolling statistics:** Captures trends over time
- **Lag features:** Provides historical context
- **Standard deviation:** Measures stability
- **Variance:** Detects unpredictability

### Model Performance
- **99.1% PR-AUC** - Excellent at identifying failures
- **98.3% Precision** - Very few false alarms
- **95% Recall** - Catches 95 out of 100 failures

### Explainability
Top 3 predictive features (all vibration-related):
1. `vibration_var_12h` (32.3%) - Vibration variance
2. `vibration_lag_24h` (14.3%) - Historical vibration
3. `vibration_std_12h` (12.5%) - Vibration stability

**Insight:** Focus maintenance on vibration monitoring!

---

## 🔧 Technologies Used

- **Python 3.10** - Core language
- **Pandas & NumPy** - Data processing
- **Scikit-learn** - ML preprocessing & metrics
- **XGBoost** - Main model (best performance)
- **Flask** - REST API
- **Docker** - Containerization
- **Matplotlib & Seaborn** - Visualizations

---

## 📈 Results

**Confusion Matrix (Test Set):**
- True Negatives: 6,959 (correct normal predictions)
- False Positives: 4 (false alarms - minimal!)
- False Negatives: 12 (missed failures - only 5%)
- True Positives: 225 (correct failure predictions)

**Business Impact:**
- 24-hour advance warning for maintenance
- Prevents unexpected downtime
- Reduces emergency repairs
- Extends equipment life
- Saves millions in costs for large facilities

---

## 📝 What I Learned

This project taught me:
- Handling severely imbalanced datasets in real-world ML
- Choosing the right evaluation metrics (PR-AUC vs accuracy)
- Feature engineering for time-series data
- Building production-ready ML systems with APIs
- Docker containerization for deployment
- The importance of explainability in AI systems
- Problem-solving when libraries don't work (XGBoost-SHAP issue)
- End-to-end ML project workflow

---

## 🚧 Future Improvements

- Add more sensor types (acoustic, electrical current)
- Implement online learning (model adapts over time)
- Create real-time monitoring dashboard
- Add automated retraining pipeline
- Multi-equipment correlation analysis

---

## 👨‍💻 About Me

**Name:** [SATHISH KRISHNAMOORTHI]  
**Role:** AI/ML Developer  
**GitHub:** [@SathishK-official](https://github.com/SathishK-official)  
**LinkedIn:** [sathishkrishnamoorthi](https://linkedin.com/in/sathishkrishnamoorthi-lnkin)  
**Email:** sathishkrishnamoorthi.contact@gmail.com

---

## 📄 License

This project is open source 

---

## 🙏 Acknowledgments

This project was completed independently as a demonstration of end-to-end machine learning system development. Built with AI-assisted coding for faster development.

---

## 📞 Contact

Have questions or suggestions? Feel free to:
- Open an issue on GitHub
- Connect with me on LinkedIn
- Send me an email

---

**⭐ If you find this project useful, please give it a star!**

---

Last Updated: January 2026

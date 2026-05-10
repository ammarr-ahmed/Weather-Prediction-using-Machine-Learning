🌦️ Weather Prediction ML Project

An AI-powered weather forecasting system that uses **Linear Regression** and **Random Forest** models trained on 25 years of hourly historical data. The pipeline compares model accuracy, integrates live data via the **Open-Meteo API**, and generates detailed hourly forecasts for the next 72 hours. Includes a GUI for interactive predictions.


🚀 Features
- End-to-end ML pipeline (data cleaning → training → prediction)
- Hourly forecasts for temperature, rainfall, and conditions
- Accuracy comparison between Linear Regression & Random Forest
- Live weather data fetching and preprocessing
- Interactive GUI for real-time predictions
- Organized, scalable project structure

🛠️ Technologies Used
- Python  
- Pandas  
- NumPy  
- Scikit-learn  
- Matplotlib  
- Open-Meteo API  
- Tkinter (GUI)  
- Joblib (model persistence)  

📂 Project Structure
```bash
WeatherPrediction/
│
├── data/                   # Historical datasets & processed CSVs
├── models/                 # Saved trained models
├── graphs/                 # Accuracy and prediction visualizations
├── explaination/           # Notes & documentation
├── src/                    # Core scripts
│   ├── 1_clean_data.py
│   ├── 2_prepare_data.py
│   ├── 3_scale_split.py
│   ├── 4_train_linear_regression.py
│   ├── 5_train_random_forest.py
│   ├── 6_compare_models.py
│   ├── 7_fetch_live_data.py
│   ├── 8_clean_scale_live.py
│   ├── 9_predict.py
│   └── gui.py              # Interactive interface
└── README.md               # Project documentation


📊 Workflow
Clean & preprocess historical dataset.

Prepare & scale features, split into train/test sets.

Train models (Linear Regression & Random Forest).

Compare accuracy with metrics and graphs.

Fetch live weather data via Open-Meteo API.

Clean & scale live data for predictions.

Predict next 72 hours (hourly forecasts).

Launch GUI for interactive predictions.


📈 Results
Random Forest generally achieves higher accuracy on non-linear patterns.

Predictions include hourly temperature, rainfall, and condition summaries.

Visualizations highlight model performance and forecast trends.



👨‍💻 Author
Developed by Muhammad Ammar Ahmad (https://github.com/ammarr-ahmed)




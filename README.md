# COVID-19 Epidemiological Dashboard

## 📋 Project Description

This is an interactive web-based dashboard for analyzing and predicting COVID-19 epidemic cases across French regions. The application uses machine learning models to forecast epidemiological trends based on mobility patterns, meteorological data, air quality metrics, and vaccination rates.

### Key Features

- **Interactive Maps**: Visualize COVID-19 cases distribution across French regions using Folium maps
- **Multi-Model Predictions**: Choose between 5 different machine learning models:
  - Random Forest
  - XGBoost
  - Linear Regression
  - Neural Networks (MLP)
  - Support Vector Machine (SVM)
- **Real-time Analytics**: Analyze trends from 2020 to 2022
- **Data Correlations**: Explore relationships between environmental factors and epidemic cases
- **PDF Report Generation**: Export analyses as professional PDF reports
- **Time Series Analysis**: Track epidemic progression over time

### Data Inputs

The model uses the following features for predictions:

**Mobility Metrics** (Google Mobility Data):
- Retail and Recreation visits
- Grocery and Pharmacy visits
- Parks visits
- Transit Stations usage
- Workplaces visits
- Residential activity

**Weather Data**:
- Minimum Temperature (°C)
- Maximum Temperature (°C)
- Average Temperature (°C)

**Air Quality**:
- PM2.5 (fine particulates)
- PM10 (particulates)
- O3 (Ozone)
- NO2 (Nitrogen Dioxide)

**Other Factors**:
- Vaccination coverage
- Regional population and area

## 🛠️ Requirements

- Python 3.8+
- pandas
- geopandas
- streamlit
- streamlit-folium
- folium
- scikit-learn
- xgboost
- joblib
- plotly
- fpdf

## 📦 Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd application
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Ensure you have the required files in the directory:
   - `dataset.csv` - Main dataset with epidemiological data
   - `regions.geojson` - GeoJSON file with French region boundaries
   - Model files:
     - `random_forest_model.pkl`
     - `xgboost_model.pkl`
     - `linear_regression_model.pkl`
     - `mlp_model.pkl`
     - `svm_model.pkl`
     - `scaler.pkl` - Feature scaler for normalization

## 🚀 Usage

Run the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`

### Dashboard Navigation

1. **Model Selection**: Use the sidebar to choose your preferred ML model
2. **Regional Analysis**: Select regions to analyze specific areas
3. **Temporal Analysis**: Explore trends over time
4. **Predictions**: View forecasted epidemic cases based on current data
5. **Correlations**: Analyze relationships between different factors and cases
6. **Export**: Generate and download PDF reports

## 📊 Data Source

- **COVID-19 Cases**: Official epidemiological data
- **Mobility Data**: Google Mobility Reports
- **Weather Data**: Meteorological stations
- **Air Quality**: Air quality monitoring networks
- **Vaccination Data**: Health administration records
- **Regional Info**: INSEE (Institut National de la Statistique et des Études Économiques)

## 🔍 Analysis Capabilities

### Statistical Analysis
- Correlation matrices
- Time series decomposition
- Regional comparisons
- Trend analysis

### Predictive Analytics
- Case predictions for next week/month
- Model performance metrics
- Feature importance analysis
- Confidence intervals

### Geospatial Analysis
- Regional heat maps
- Geographic distribution patterns
- Regional risk assessment

## 📝 Dataset Structure

The dataset includes 12,664 records covering:
- **Time Period**: February 2020 - 2022
- **Regions**: 13 French administrative regions
- **Granularity**: Daily observations per region
- **Features**: 19 input variables + 1 target variable

## 🤖 Models

All models are pre-trained and stored as pickle files. The application:
1. Loads pre-trained models from disk
2. Scales new input data using the stored scaler
3. Generates predictions
4. Displays model-specific metrics and insights

### Model Performance

Each model has been evaluated on test data with metrics including:
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

## 📄 Outputs

- **Interactive Dashboard**: Real-time visualizations
- **PDF Reports**: Comprehensive analysis with charts and statistics
- **CSV Exports**: Data tables for further analysis

## 🏗️ Project Structure

```
application/
├── app.py                      # Main Streamlit application
├── dataset.csv                 # Main dataset
├── regions.geojson            # Regional boundaries
├── random_forest_model.pkl     # Trained models
├── xgboost_model.pkl
├── linear_regression_model.pkl
├── mlp_model.pkl
├── svm_model.pkl
├── scaler.pkl                 # Feature scaler
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## 🔐 Security & Privacy

- No personal identifiable information is stored
- Data is processed locally on your machine
- Models were trained on aggregated regional data

## 📚 Educational Context

This project was developed as part of a school curriculum (SMI S6 - Data Science Project) to demonstrate:
- Machine learning model implementation
- Geospatial data visualization
- Interactive dashboard development
- Time series analysis
- Data preprocessing and feature engineering

## 🤝 Contributing

For improvements or bug reports, please open an issue or contact the project maintainers.

## 📄 License

[Add appropriate license information]

## 👤 Author

Ahmed Mohati

## 📞 Contact

For questions or support, please reach out through the project repository.

---

**Last Updated**: January 2026
**Status**: Active Development

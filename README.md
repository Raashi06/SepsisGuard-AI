# SepsisGuard AI

## AI-Based Early Sepsis Prediction & Monitoring System

SepsisGuard AI is an academic capstone project that explores the use of machine learning for sepsis-related prediction using patient data.

## Project Overview

The project uses the PhysioNet Computing in Cardiology Challenge 2019 dataset to develop a machine-learning model and demonstrate its workflow through web and mobile prototypes.

## Project Components

### Machine Learning
- Data preprocessing
- Missing-value handling
- Feature engineering
- XGBoost model
- Model evaluation

### Web Prototype
Developed using Streamlit.

Features:
- Overview
- CSV Monitoring
- Manual Entry
- Patient Explorer
- Model Information

### Backend
Developed using FastAPI.

- Backend health endpoint
- Model-status endpoint
- Model and preprocessing component loading

### Mobile Application
Developed using Flutter and Dart.

- Login and Signup
- Profile Setup
- Dashboard
- Simulated Vital Monitoring
- History
- Profile

## Technologies Used

- Python
- XGBoost
- Pandas
- Scikit-learn
- Streamlit
- FastAPI
- Flutter
- Dart

## Model Evaluation

| Metric | Result |
|---|---:|
| Accuracy | 87.41% |
| Precision | 9% |
| Recall | 52.09% |
| F1-Score | 15.34% |
| ROC-AUC | 0.7949 |
| PR-AUC | 0.0994 |

## Important Limitations

- This is an academic prototype.
- The model has not been clinically validated.
- The Flutter monitoring readings are simulated.
- Real wearable-device integration has not been implemented.
- Complete verified integration between the Flutter app and the 53-feature ML pipeline is not implemented.
- The system is not intended for diagnosis, treatment, or medical decision-making.

## Future Scope

- Complete mobile app and backend integration
- Real wearable-device integration
- Further model evaluation and validation
- Clinical validation
- Improved monitoring and visualization

## Disclaimer

SepsisGuard AI is developed for academic and educational purposes only. It is not a medical device and must not be used for clinical diagnosis or treatment decisions.

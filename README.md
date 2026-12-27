# Predictive Analytics and Model Deployment

## Problem
Predict which bank customers will subscribe to a term deposit, so calls can be targeted.

## Pipeline architecture
OpenML data -> cleaning -> feature engineering -> scaling and one-hot encoding
-> 4 models compared -> best saved with joblib -> FastAPI (/predict) + dashboard (/)

## Results
Best model: Gradient Boosting
Test ROC-AUC 0.805, precision 0.357, recall 0.637, F1 0.457

model,cv_auc,accuracy,precision,recall,f1,test_auc
Logistic Regression,0.764,0.755,0.269,0.636,0.378,0.771
Random Forest,0.789,0.847,0.395,0.573,0.467,0.803
Gradient Boosting,0.794,0.823,0.357,0.637,0.457,0.805
Neural Network,0.781,0.894,0.618,0.243,0.349,0.787

## Run
pip install -r requirements.txt
uvicorn app:app

## Limitations
Older data from one Portuguese bank. The score is a ranking score, not a calibrated probability.

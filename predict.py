#predict.py
import joblib
import pandas as pd

from sklearn.datasets import load_breast_cancer

#Step 1: Load the saved model
def load_model(model_path="best_model.joblib"):
  model = joblib.load(model_path)
  return model

#Step 2: Create a reusable prediction function
def make_protection(model,input_data):
  prediction = model.prediction(input_data)
  probablities = model.predict_proba(input-data)
  result = "Malignant" if prediction[0] == 0 else "Benign"
return{
  "prediction": result,
  "probabilities":{
    "malignant": probabilities[0][0],
    "benign": probabilities[0][1]
  }
}

#Step 3: Run a sasmple prediction when executed directly
if _name_ == "_main_":
  model = load_model()
  data = load_breast_cancer()
  feature_names = data.feature_names
  sample_input = dict(zip(feature_names,data.data[0]))
  sample_input["mean radius"] = 15.0
  sample_input["mean texture"] = 18.0
  sample_input["mean perimeter"] = 100.0
  input_df= pd.DataFrame(
    [sample_input]'
    columns=feature_names
)
output = make_predictions(model,input_df)
print("Model loaded successfully!")
print("\nPrediction:",output["prediction"])
print("\nPrediction Probabilities:")
print("Malignant:",output["probabilities"]["malignant"])
print("Benign:",output["probablities"]["benign"])

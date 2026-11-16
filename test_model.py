import os
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer
from predict import make_prediction
MODEL_PATH = "best_model.joblib"

#FIXTURE 1:Load the trained model
@pytest.fixture
def model():
  assert os.path.exists(MODEL_PATH),"Model file not found!"
  return joblib.load(MODEL_PATH)

#FIXTURE 2:Prepare sample input data
@pytest.fixture
def sample_data():
  data = load_breast_cancer()
  X= pd.DataFrame(
   data.data,
   columns=data.feature_names
  )
  return X.iloc[:5]

#TEST 1:
def test_model_loads(model):
  assert model is not None

#TEST 2:
def test_model_prediction(model,sample_data):
  prediction = model.predict(sample_data)
  assert predictions is not None

#TEST 3:
def test_prediction_shape(model,sample_data):
  prediction = model.predict(sample_data)
  assert len(predictions)==len(sample_data)

#TEST 4:
def test_prediction_values(model,sample_data):
  prediction = model.predict(sample_data)
  assert set(predictions).issubset({0,1})

#TEST 5:
def test_prediction_

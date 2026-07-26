from fastapi import FastAPI
from pydantic import BaseModel
from prefect import flow, task
import mlflow
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

app = FastAPI()

@task
def setup_mlflow():
  mlflow.set_tracking_uri("http://127.0.0.1:5000")
  mlflow.set_experiment("wine_experiment")

@task 
def load_data():
  data = load_wine()
  X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42
  )
  return X_train, X_test, y_train, y_test

@task
def train_model(X_train, y_train, X_test, y_test):
    model = RandomForestClassifier()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    with mlflow.start_run():
        mlflow.log_metric("accuracy", accuracy)
        mlflow.sklearn.log_model(model, "model")
    return accuracy

@flow
def wine_model_training_flow():
    setup_mlflow()
    X_train, X_test, y_train, y_test = load_data()
    accuracy = train_model(X_train, y_train, X_test, y_test)
    return accuracy

@app.get("/train")
def train():
    accuracy = wine_model_training_flow()
    return {"accuracy": accuracy}
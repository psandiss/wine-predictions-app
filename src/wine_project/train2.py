import streamlit as st
import mlflow
import mlflow.sklearn
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

#definir URI mlflow
#mlflow.set_tracking_uri("http://127.0.0.1:5000")

mlflow.set_experiment("wine_experiment")

def train_wine_model():
  data = load_wine()
  X_train, X_test, y_train, y_test = train_test_split(
      data.data, data.target, test_size=0.2, random_state=42
  )
  model = RandomForestClassifier()
  model.fit(X_train, y_train)

  predictions = model.predict(X_test)
  accuracy = accuracy_score(y_test, predictions)

  #Registro pro MLflow
  with mlflow.start_run():
    mlflow.log_metric("accuracy", accuracy)
    mlflow.sklearn.log_model(model, "model")

  return accuracy, X_train, X_test, y_train, y_test, predictions

#streamlit
st.title("Wine Quality Predictions")
st.write("Este app treina um modelo")

if st.button("Treinar modelo:"):
  accuracy, X_train, X_test, y_train, y_test, predictions = train_wine_model()
  st.success(f"Acuracia de: {accuracy: .4f}")

  st.write("### Graficos de Distribuição")

  #Grafico de conjunto de treino
  train_df = pd.DataFrame(X_train, columns=load_wine().feature_names)
  train_df['target'] = y_train
  fig_train = px.histogram(train_df, x='target', title= "Hist Classes X_train")
  st.plotly_chart(fig_train)

  #Grafico de distribuição teste
  test_df = pd.DataFrame(X_test, columns=load_wine().feature_names)
  test_df['target'] = y_test
  fig_test = px.histogram(test_df, x='target', title= "Hist Classes X_train")
  st.plotly_chart(fig_test)


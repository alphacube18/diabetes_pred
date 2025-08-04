import streamlit as st
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Copy your Logistic_Regression class here
class Logistic_Regression():
  def __init__(self,learning_rate,no_of_iterations):
    self.learning_rate=learning_rate
    self.no_of_iterations=no_of_iterations


  def fit(self,X,Y):
    #number of datapaoint in dataset->m  number of input features->n
    self.m , self.n=X.shape
    #initiating weight and biased value
    self.w=np.zeros(self.n)
    self.b=0
    self.X=X
    self.Y=Y
    #implementing gradient descent
    for i in range(self.no_of_iterations):
      self.update_weight()


  def update_weight(self):
    y_prediction=self.predict(self.X)
    y_hat=1/(1+ np.exp(-(self.X.dot(self.w)+self.b)))

    dw=(1/self.m)*np.dot(self.X.T,(y_hat-self.Y))
    db=(1/self.m)*np.sum(y_hat-self.Y)

    #updating weights
    self.w=self.w - self.learning_rate*(dw)
    self.b=self.b - self.learning_rate*(db)

#sigmoid equation and decision boundry

  def predict(self,X):
   y_prediction=1/(1+ np.exp(-(X.dot(self.w)+self.b)))
   y_prediction=np.where(y_prediction>0.5,1,0)
   return y_prediction


# Load the diabetes dataset
diabities_dataset=pd.read_csv('(Copy) diabetes.csv')

# Separate the features and target
features=diabities_dataset.drop(columns='Outcome',axis=1)
target=diabities_dataset['Outcome']

# Standardize the data
scaler = StandardScaler()
scaler.fit(features)
standardized_data = scaler.transform(features)
features = standardized_data

# Train the model
X_train, X_test, Y_train, Y_test = train_test_split(features, target, test_size=0.2, random_state=2)
classifier = Logistic_Regression(learning_rate=0.01, no_of_iterations=1000)
classifier.fit(X_train, Y_train)


# Create the Streamlit app
st.title("Diabetes Prediction App")

# Get user input
pregnancies = st.text_input("Number of Pregnancies")
glucose = st.text_input("Glucose Level")
blood_pressure = st.text_input("Blood Pressure")
skin_thickness = st.text_input("Skin Thickness")
insulin = st.text_input("Insulin Level")
bmi = st.text_input("BMI")
dpf = st.text_input("Diabetes Pedigree Function")
age = st.text_input("Age")

# Create a button to make a prediction
if st.button("Predict"):
    # Convert the input to a numpy array
    input_data = np.asarray([[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]])
    
    # Standardize the input
    std_data = scaler.transform(input_data)
    
    # Make a prediction
    prediction = classifier.predict(std_data)
    
    if prediction[0] == 0:
        st.write("The person is not diabetic")
    else:
        st.write("The person is diabetic")
import gradio as gr
import pandas as pd
import pickle
import numpy as np

with open("loan_predictor.pkl","rb") as file:
    model = pickle.load(file)


def predict_loan( Gender,
    Married,
    Dependents,
    Education,
    Self_Employed,
    ApplicantIncome,
    CoapplicantIncome,
    LoanAmount,
    Loan_Amount_Term,
    Credit_History,
    Property_Area)  :

    input_df = pd.DataFrame({
        "Gender": [Gender],
        "Married": [Married],
        "Dependents": [Dependents],
        "Education": [Education],
        "Self_Employed": [Self_Employed],
        "ApplicantIncome": [ApplicantIncome],
        "CoapplicantIncome": [CoapplicantIncome],
        "LoanAmount": [LoanAmount],
        "Loan_Amount_Term": [Loan_Amount_Term],
        "Credit_History": [Credit_History],
        "Property_Area": [Property_Area]
    })

    prediction = model.predict(input_df)[0]
    return f"Loan status: {prediction}"


run = gr.Interface(
    fn=predict_loan,
    inputs = [
    gr.Dropdown(["Male", "Female"], label="Gender"),
    gr.Dropdown(["Yes", "No"], label="Married"),
    gr.Dropdown(["0", "1", "2", "3+"], label="Dependents"),
    gr.Dropdown(["Graduate", "Not Graduate"], label="Education"),
    gr.Dropdown(["Yes", "No"], label="Self_Employed"),
    gr.Slider(minimum=0, maximum=100000, step=500, label="ApplicantIncome"),
    gr.Slider(minimum=0, maximum=100000, step=500, label="CoapplicantIncome"),
    gr.Slider(minimum=0, maximum=1000, step=1, label="LoanAmount"),
    gr.Slider(minimum=0, maximum=480, step=12, label="Loan_Amount_Term"),
    gr.Dropdown([0, 1], label="Credit_History"),
    gr.Dropdown(["Urban", "Semiurban", "Rural"], label="Property_Area"),
    ],
    outputs="text",
    title="Loan status prediction",
    description="enter customer details here"
)

run.launch()
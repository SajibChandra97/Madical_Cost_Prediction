import gradio as gr
import pandas as pd
import pickle


with open("insurance_model.pkl", "rb") as f:
    model = pickle.load(f)

def predict_charges(age, sex, bmi, children, smoker, region):

    input_df = pd.DataFrame([ [
        age, sex, bmi, children, smoker, region
    ]],
    columns=["age", "sex", "bmi", "children", "smoker", "region"])

    pred = model.predict(input_df)[0]
    return f"Estimated Cost: ${pred:.2f}"

app = gr.Interface(
    fn=predict_charges,
    inputs=[
        gr.Number(label="Age"),
        gr.Radio(["male", "female"], label="Sex"),
        gr.Number(label="BMI"),
        gr.Slider(0, 5, step=1, label="Children"),
        gr.Radio(["yes", "no"], label="Smoker"),
        gr.Dropdown(["northeast", "northwest", "southeast", "southwest"], label="Region")
    ],
    outputs="text",
    title="Insurance Cost Predictor"
)

app.launch(share=True)


import numpy as np
import pandas as pd
import pickle
import gradio as gr

with open ('gb_model.pkl', 'rb') as file:
    model = pickle.load(file)

def insurance_charges_predictor(age, sex, bmi, children, smoker, region):
    input_df = pd.DataFrame([[age, sex, bmi, children, smoker, region]],
                            columns=['age', 'sex', 'bmi', 'children', 'smoker', 'region'])
    
    charges = model.predict(input_df)[0]

    return np.round(charges, 3)

inputs_format = [
    gr.Number(label='Age:', value=35),
    gr.Radio(['female', 'male'], label='Sex:'),
    gr.Number(label='BMI:', value=30),
    gr.Dropdown([0, 1, 3, 2, 5, 4], label='Number of Children:', value=0),
    gr.Radio(['yes', 'no'], label='Are you a smoker?'),
    gr.Dropdown(['southwest', 'southeast', 'northwest', 'northeast'], label='Region:')
]

app = gr.Interface(
    fn=insurance_charges_predictor,
    inputs=inputs_format,
    outputs='number',
    title='Insurance Charge Predictor'
)


app.launch()
import streamlit as st
import pandas as pd
import joblib
model=joblib.load(r'C:\Users\p1304\OneDrive\Desktop\Heart_deseas\myenv\knn_heart_model.pkl')
scaler=joblib.load(r'C:\Users\p1304\OneDrive\Desktop\Heart_deseas\myenv\heart_scaler.pkl')
columns=joblib.load(r'C:\Users\p1304\OneDrive\Desktop\Heart_deseas\myenv\heart_columns.pkl')
st.title('Heart Disease prediction')
st.markdown('provide the following details')
age=st.slider('Age',18,100,46)
sex=st.selectbox('SEX',['M','F'])
Chestpain=st.selectbox('Chest Pain Type', ['ATA', 'NAP', 'ASY', 'TA'])
RestingBP=st.number_input('Resting Blood Pressure(mm hg)', 80,200,120 )
cholesterol=st.number_input('Cholesterol(mg/dl)', 100,600,200)
fastingBS=st.selectbox('Fasting Blood Sugar > 120 mg/dl', [0, 1])
restingEcg=st.selectbox('Resting Electrocardiographic Results', ['Normal','ST','LVH'])
maxHr=st.slider('maxHR',60,220,150)
ExcersieAngina=st.selectbox('Exercise Angina',['Y','N'])
oldpeak=st.number_input('oldpeak',0.0,6.0,1.0)
st_slope=st.selectbox('slope of st ',['UP','Flat','Down'])
if st.button('Predict'):
    raw_data={
        'Age':age,
        'RestingBP':RestingBP,
        'Cholesterol':cholesterol,
        'FastingBS':fastingBS,
        'MaxHR':maxHr,
        'Oldpeak':oldpeak,
        'Sex_'+sex:1,
        'ChestPainType_'+Chestpain:1,
        'RestingECG_'+restingEcg:1,
        'ExerciseAngina_'+ExcersieAngina:1,
        'ST_slope_'+st_slope:1
    }
    input_df = pd.DataFrame([raw_data])

    for col in columns:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[columns]

  
    scaled_input = scaler.transform(input_df)

   
    prediction = model.predict(scaled_input)[0]

    
    if prediction == 1:
        st.error("⚠️ High Risk of Heart Disease")
    else:
        st.success("✅ Low Risk of Heart Disease")
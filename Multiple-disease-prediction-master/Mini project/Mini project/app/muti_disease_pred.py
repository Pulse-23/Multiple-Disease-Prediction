# -*- coding: utf-8 -*-

import pickle
from chatbot_module import generate_chatbot_response
import streamlit as st
from streamlit_option_menu import option_menu
import pandas as pd

# Set page configurationn
st.set_page_config(page_title="Health Assistant",
                   layout="wide",
                   page_icon="🧑‍⚕️")


# loading the saved models

diabetes_model = pickle.load(open('C:/Users/DELL/Documents/Mini project/Mini project/Mini project/saved_files/diabetes_model.sav', 'rb'))

heart_disease_model = pickle.load(open('C:/Users/DELL/Documents/Mini project/Mini project/Mini project/saved_files/heart_disease_model.sav', 'rb'))

parkinsons_model = pickle.load(open('C:/Users/DELL/Documents/Mini project/Mini project/Mini project/saved_files/parkinsons_model.sav', 'rb'))

lung_cancer_model=pickle.load(open('C:/Users/DELL/Documents/Mini project/Mini project/Mini project/saved_files/lung_cancer_model.sav','rb'))

breast_cancer_model = pickle.load(open('C:/Users/DELL/Documents/Mini project/Mini project/Mini project/saved_files/breast_cancer_model.sav', 'rb'))

# sidebar for navigation
with st.sidebar:
    selected = option_menu('Multiple Disease Prediction System',

                           ['Diabetes Prediction',
                            'Heart Disease Prediction',
                            'Parkinsons Prediction',
                            'Lung Cancer',
                            'Breast Cancer Prediction',
                            'Symptom Checker Chatbot'],
                           menu_icon='hospital-fill',
                           icons=['activity', 'heart', 'person','lungs','person'],
                           default_index=0)


if selected == "Diabetes Prediction":

    st.title("Diabetes Prediction")
    st.markdown("""
    **Diabetes** is a chronic condition that affects how your body turns food into energy.
    It results in high blood sugar levels over a prolonged period.

    **Causes include:**
    - Genetic predisposition
    - Poor diet and lack of physical activity
    - Obesity
    - Insulin resistance
    """)

    # Input layout
    col1, col2, col3 = st.columns(3)

    with col1:
        pregnancies = st.text_input("Number of Pregnancies", placeholder="e.g., 2")
        skin_thickness = st.text_input("Skin Thickness value (mm)", placeholder="e.g., 20")
        st.markdown("**Diabetes Pedigree Function value** – Shows genetic risk. Higher value means more hereditary influence.")
        diabetes_pedigree = st.text_input("Enter Diabetes Pedigree Function value", placeholder="e.g., 0.627")

    with col2:
        glucose = st.text_input("Glucose Level", placeholder="e.g., 120")
        insulin = st.text_input("Insulin Level (mu U/ml)", placeholder="e.g., 80")
        age = st.text_input("Age of the Person", placeholder="e.g., 33")

    with col3:
        blood_pressure = st.text_input("Blood Pressure value (mm Hg)", placeholder="e.g., 70")
        weight = st.text_input("Weight (kg)", placeholder="e.g., 65")
        height = st.text_input("Height (cm)", placeholder="e.g., 165")
        bmi = None
        bmi_display = ""
        if weight and height:
            try:
                w = float(weight)
                h = float(height)
                bmi = round(w / ((h / 100) ** 2), 2)
                bmi_display = str(bmi)
            except:
                bmi_display = "Invalid input"

        st.text_input("BMI value (calculated)", value=bmi_display, disabled=True)

    diabetes_diagnosis = ''

    if st.button("Diabetes Test Result"):
        user_input = [pregnancies, glucose, blood_pressure, skin_thickness,
                      insulin, bmi, diabetes_pedigree, age]

        if '' in user_input or bmi is None:
            st.error("Please fill in all fields correctly.")
        else:
            user_input = [float(i) for i in user_input]
            diabetes_prediction = diabetes_model.predict([user_input])

            if diabetes_prediction[0] == 1:
                diabetes_diagnosis = "The person is likely to have diabetes"
            else:
                diabetes_diagnosis = "The person is not likely to have diabetes"

    st.success(diabetes_diagnosis)

# Heart Disease Prediction Page
elif selected == 'Heart Disease Prediction':

    # page title
    st.title('Heart Disease Prediction')

    st.markdown("""
    **Heart Disease** refers to various types of heart conditions, including coronary artery disease.

    **Causes include:**
    - High blood pressure and cholesterol
    - Smoking
    - Poor diet and lack of exercise
    - Diabetes
    """)

    thal_options = [("Select", None), ("Normal", 0), ("Fixed defect", 1), ("Reversible defect", 2)]
    cp_options = [("Select", None),
              ("Chest pain during activity", 0),
              ("Unusual chest pain", 1),
              ("Chest pain not related to heart", 2),
              ("No chest pain (silent issue)", 3)]


    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.text_input("Age", placeholder="e.g., 45")

    with col2:
       sex = dict([("Select", None), ("Male", 0), ("Female", 1)])[st.selectbox("Sex", ["Select", "Male", "Female"])]

    with col3:
        cp = st.selectbox("Chest Pain Types", cp_options, format_func=lambda x: x[0])[1]

    with col1:
        trestbps = st.text_input("Resting Blood Pressure", placeholder="e.g., 120")

    with col2:
        chol = st.text_input("Serum Cholesterol (mg/dl)", placeholder="e.g., 240")

    with col3:
        fbs = dict([("Select", None), ("Yes", 1), ("No", 0)])[st.selectbox("Fasting Blood Sugar > 120 mg/dl", ["Select", "Yes", "No"])]

    with col1:
        restecg = st.text_input('Resting Electrocardiographic results', placeholder="e.g., 0, 1, or 2")

    with col2:
        thalach = st.text_input("Maximum Heart Rate Achieved", placeholder="e.g., 150")

    with col3:
        exang = dict([("Select", None), ("Yes", 1), ("No", 0)])[st.selectbox("Exercise Induced Angina", ["Select", "Yes", "No"])]
    with col1:
        oldpeak = st.text_input("ST depression induced by exercise", placeholder="e.g., 1.4")

    with col2:
        slope = st.text_input("Slope of the peak exercise ST segment", placeholder="e.g., 1")

    with col3:
        ca = st.text_input("Major vessels colored by fluoroscopy", placeholder="e.g., 0 to 3")

    with col1:
        thal = st.selectbox("Thalassemia type", thal_options, format_func=lambda x: x[0])[1]

    # code for Prediction
    heart_diagnosis = ''

    # creating a button for Prediction

    if st.button('Heart Disease Test Result'):

        user_input = [age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]

        if '' in user_input:
            st.error("Please fill in all fields.")
        else:
            user_input = [float(x) for x in user_input]


        heart_prediction = heart_disease_model.predict([user_input])

        if heart_prediction[0] == 1:
            heart_diagnosis = 'The person is having heart disease'
        else:
            heart_diagnosis = 'The person does not have any heart disease'

    st.success(heart_diagnosis)

# Parkinson's Prediction Page
elif selected == "Parkinsons Prediction":

    # Page title
    st.title("Parkinson's Disease Prediction")
    st.markdown("""
    **Parkinson’s Disease** is a progressive nervous system disorder that affects movement.

    **Causes include:**
    - Loss of dopamine-producing brain cells
    - Genetic mutations
    - Exposure to toxins or environmental factors
    """)

    # Voice Frequency and Variability Features
    st.markdown("### Voice Frequency and Variability Features")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown("**MDVP:Fo(Hz)** – Average pitch of the voice.")
        fo = st.text_input("Enter MDVP:Fo(Hz)", placeholder="e.g., 120.5")

        st.markdown("**MDVP:Jitter(Abs)** – Absolute pitch variation.")
        Jitter_Abs = st.text_input("Enter Jitter (Abs)", placeholder="e.g., 0.00005")

        st.markdown("**MDVP:Shimmer** – Amplitude variation in speech signal.")
        Shimmer = st.text_input("Enter MDVP:Shimmer", placeholder="e.g., 0.03")

        st.markdown("**MDVP:APQ** – Overall amplitude variation.")
        APQ = st.text_input("Enter MDVP:APQ", placeholder="e.g., 0.02")

    with col2:
        st.markdown("**MDVP:Fhi(Hz)** – Highest pitch while speaking.")
        fhi = st.text_input("Enter MDVP:Fhi(Hz)", placeholder="e.g., 150.3")

        st.markdown("**MDVP:RAP** – Relative pitch fluctuation in short intervals.")
        RAP = st.text_input("Enter MDVP:RAP", placeholder="e.g., 0.003")

        st.markdown("**MDVP:Shimmer(dB)** – Shimmer in decibels.")
        Shimmer_dB = st.text_input("Enter MDVP:Shimmer(dB)", placeholder="e.g., 0.26")

        st.markdown("**Shimmer:DDA** – Avg. absolute diff. of amplitude between cycles.")
        DDA = st.text_input("Enter Shimmer:DDA", placeholder="e.g., 0.04")

    with col3:
        st.markdown("**MDVP:Flo(Hz)** – Lowest pitch while speaking.")
        flo = st.text_input("Enter MDVP:Flo(Hz)", placeholder="e.g., 85.6")

        st.markdown("**MDVP:PPQ** – Pitch period variation (jitter measure).")
        PPQ = st.text_input("Enter MDVP:PPQ", placeholder="e.g., 0.0042")

        st.markdown("**Shimmer:APQ3** – Amplitude variation over 3 cycles.")
        APQ3 = st.text_input("Enter Shimmer:APQ3", placeholder="e.g., 0.013")

        st.markdown("**NHR (Noise-to-Harmonic Ratio)** – More noise = worse.")
        NHR = st.text_input("Enter NHR", placeholder="e.g., 0.04")

    with col4:
        st.markdown("**MDVP:Jitter(%)** – Frequency variation (tremors).")
        Jitter_percent = st.text_input("Enter Jitter (%)", placeholder="e.g., 0.005")

        st.markdown("**Jitter:DDP** – Avg. difference of pitch periods.")
        DDP = st.text_input("Enter Jitter:DDP", placeholder="e.g., 0.009")

        st.markdown("**Shimmer:APQ5** – Amplitude variation over 5 cycles.")
        APQ5 = st.text_input("Enter Shimmer:APQ5", placeholder="e.g., 0.017")

        st.markdown("**HNR (Harmonics-to-Noise Ratio)** – Higher = better quality.")
        HNR = st.text_input("Enter HNR", placeholder="e.g., 20.5")

    # Nonlinear measures
    st.markdown("### Nonlinear Measures (Detect Complexity in Speech)")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown("**RPDE** – Unpredictability in voice (nonlinear feature).")
        RPDE = st.text_input("Enter RPDE", placeholder="e.g., 0.48")

    with col2:
        st.markdown("**DFA** – Fractal scaling of the signal.")
        DFA = st.text_input("Enter DFA", placeholder="e.g., 0.7")

    with col3:
        st.markdown("**Spread1** – Variation from average voice patterns.")
        spread1 = st.text_input("Enter Spread1", placeholder="e.g., -5.5")

    with col4:
        st.markdown("**Spread2** – Spread in a different dimension.")
        spread2 = st.text_input("Enter Spread2", placeholder="e.g., 0.45")

    with col1:
        st.markdown("**D2** – Speech signal complexity.")
        D2 = st.text_input("Enter D2", placeholder="e.g., 2.3")

    with col2:
        st.markdown("**PPE (Pitch Period Entropy)** – Randomness in pitch.")
        PPE = st.text_input("Enter PPE", placeholder="e.g., 0.2")

    # Prediction section
    parkinsons_diagnosis = ''

    if st.button("Parkinson's Test Result"):

        user_input = [fo, fhi, flo, Jitter_percent, Jitter_Abs,
                      RAP, PPQ, DDP, Shimmer, Shimmer_dB, APQ3, APQ5,
                      APQ, DDA, NHR, HNR, RPDE, DFA, spread1, spread2, D2, PPE]

        if '' in user_input:
            st.error("Please fill in all fields.")
        else:
            user_input = [float(x) for x in user_input]
            parkinsons_prediction = parkinsons_model.predict([user_input])

            if parkinsons_prediction[0] == 1:
                parkinsons_diagnosis = "The person has Parkinson's disease"
            else:
                parkinsons_diagnosis = "The person does not have Parkinson's disease"

    st.success(parkinsons_diagnosis)

    
    
elif selected == 'Lung Cancer':

    # Page title
    st.title('Lung Cancer Prediction')
    st.markdown("""
    **Lung Cancer** is a type of cancer that begins in the lungs and is often associated with smoking.

    **Causes include:**
    - Tobacco smoke  
    - Exposure to asbestos, radon, or pollution  
    - Family history
    """)

    options = [("Select", None), ("Yes", 2), ("No", 1)]

    # Getting the input data from the user
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        Yellow_fingers = st.selectbox('Appearance of yellow', options, format_func=lambda x: x[0])[1]
    with col2:
        Anxiety = st.selectbox('Anxiety', options, format_func=lambda x: x[0])[1]
    with col3:
        PeerPressure = st.selectbox('Peer Pressure', options, format_func=lambda x: x[0])[1]
    with col4:
        Chronic_Disease = st.selectbox('Chronic Disease', options, format_func=lambda x: x[0])[1]
    with col5:
        Fatigue = st.selectbox('Fatigue', options, format_func=lambda x: x[0])[1]
    with col1:
        Allergy = st.selectbox('Allergy', options, format_func=lambda x: x[0])[1]
    with col2:
        Wheezing = st.selectbox('Wheezing', options, format_func=lambda x: x[0])[1]
    with col3:
        Alcohol_Consuming = st.selectbox('Alcohol Consuming', options, format_func=lambda x: x[0])[1]
    with col4:
        Coughing = st.selectbox('Coughing', options, format_func=lambda x: x[0])[1]
    with col5:
        Swallowing_difficulty = st.selectbox('Swallowing Difficulty', options, format_func=lambda x: x[0])[1]
    with col1:
        Chest_pain = st.selectbox('Chest Pain', options, format_func=lambda x: x[0])[1]

    # Code for Prediction
    if st.button("Lung Cancer Test Result"):
        user_input = [Yellow_fingers, Anxiety, PeerPressure, Chronic_Disease, Fatigue,
                      Allergy, Wheezing, Alcohol_Consuming, Coughing,
                      Swallowing_difficulty, Chest_pain]

        # Validate for unselected inputs
        if None in user_input:
            st.error("⚠️ Please make sure all questions are answered (Yes/No).")
        else:
            try:
                prediction = lung_cancer_model.predict([user_input])
                if prediction[0] == 0:
                    st.success("✅ The person does NOT have lung cancer.")
                else:
                    st.error("⚠️ The person has Lung Cancer.")
            except Exception as e:
                st.error(f"An error occurred during prediction: {str(e)}")



elif selected == "Symptom Checker Chatbot":
    st.title("🩺 Symptom Checker Chatbot")

    user_input = st.text_area("Describe your symptoms (e.g., fever, headache, nausea):")

    if st.button("Get Diagnosis"):
        if user_input:
            result = generate_chatbot_response(user_input)
            st.markdown(result)
        else:
            st.warning("Please enter some symptoms.")
   # Step 1: Import necessary libraries
elif selected == 'Breast Cancer Prediction':
    st.title("Breast Cancer Prediction")
    st.markdown("""
    **Breast cancer** is a disease in which cells in the breast grow out of control. Early detection through screening improves outcomes.

    **Common features used in prediction include:**
    - Cell radius, texture, perimeter, area
    - Smoothness, compactness, concavity
    - Symmetry and fractal dimension
    """)

    col1, col2, col3 = st.columns(3)

    with col1:
        radius_mean = st.text_input("Mean Radius", placeholder="e.g., 14.2")
        texture_mean = st.text_input("Mean Texture", placeholder="e.g., 20.0")
        perimeter_mean = st.text_input("Mean Perimeter", placeholder="e.g., 90.0")
        area_mean = st.text_input("Mean Area", placeholder="e.g., 600.0")

    with col2:
        smoothness_mean = st.text_input("Mean Smoothness", placeholder="e.g., 0.10")
        compactness_mean = st.text_input("Mean Compactness", placeholder="e.g., 0.12")
        concavity_mean = st.text_input("Mean Concavity", placeholder="e.g., 0.15")
        concave_points_mean = st.text_input("Mean Concave Points", placeholder="e.g., 0.08")

    with col3:
        symmetry_mean = st.text_input("Mean Symmetry", placeholder="e.g., 0.18")
        fractal_dimension_mean = st.text_input("Mean Fractal Dimension", placeholder="e.g., 0.06")

    breast_diagnosis = ''

    if st.button("Breast Cancer Test Result"):
        features = [radius_mean, texture_mean, perimeter_mean, area_mean,
                    smoothness_mean, compactness_mean, concavity_mean,
                    concave_points_mean, symmetry_mean, fractal_dimension_mean]

        if '' in features:
            st.error("Please fill in all fields.")
        else:
            try:
                features = [float(i) for i in features]
                prediction = breast_cancer_model.predict([features])

                if prediction[0] == 1:
                    breast_diagnosis = "The person is likely to have breast cancer"
                else:
                    breast_diagnosis = "The person is not likely to have breast cancer"
            except:
                st.error("Please enter valid numerical values.")

    st.success(breast_diagnosis)

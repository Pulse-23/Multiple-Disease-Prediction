import pandas as pd


# Load datasets
df_symptoms_disease = pd.read_csv('C:/Users/DELL/Documents/Mini project/Mini project/Mini project/datasets/Symptoms_disease.csv')
df_symptoms_disease.columns = df_symptoms_disease.columns.str.strip() 
df_description = pd.read_csv("C:/Users/DELL/Documents/Mini project/Mini project/Mini project/datasets/symptom_Description.csv")
df_precautions = pd.read_csv("C:/Users/DELL/Documents/Mini project/Mini project/Mini project/datasets/symptom_precaution.csv")

# Get all columns that start with 'Symptom'
symptom_columns = [col for col in df_symptoms_disease.columns if col.lower().startswith("symptom")]
# Extract all unique symptoms
all_symptoms = set()
for col in symptom_columns:
    all_symptoms.update(df_symptoms_disease[col].dropna().str.lower().str.strip())


def extract_known_symptoms(user_text):
    user_words = user_text.lower().replace(',', '').split()
    matched = [symptom for symptom in all_symptoms if any(word in symptom for word in user_words)]
    return matched

def predict_disease(symptoms_list):
    df_symptoms_disease.columns = df_symptoms_disease.columns.str.strip()
    symptom_columns = [col for col in df_symptoms_disease.columns if col.lower().startswith("symptom")]

    # Normalize input symptoms
    symptoms_list = [s.lower().strip() for s in symptoms_list]

    # Match if any user symptom is a partial match in the row
    def row_has_match(row):
        return any(
            any(user_symptom in str(cell).lower() for cell in row)
            for user_symptom in symptoms_list
        )

    matched_rows = df_symptoms_disease[df_symptoms_disease[symptom_columns].apply(row_has_match, axis=1)]

    if not matched_rows.empty:
        disease_counts = matched_rows['Disease'].value_counts()
        top_disease = disease_counts.idxmax()
        return top_disease

    return None


def get_disease_info(disease):
    desc_row = df_description[df_description['Disease'].str.lower() == disease.lower()]
    precaution_row = df_precautions[df_precautions['Disease'].str.lower() == disease.lower()]

    description = desc_row['Description'].values[0] if not desc_row.empty else "No description available."
    precautions = precaution_row.iloc[0, 1:].dropna().tolist() if not precaution_row.empty else []

    return description, precautions

def generate_chatbot_response(user_input):
    matched_symptoms = extract_known_symptoms(user_input)
    if not matched_symptoms:
        return "⚠️ Sorry, I couldn't identify any known symptoms. Please rephrase."

    predicted_disease = predict_disease(matched_symptoms)
    if not predicted_disease:
        return "🤔 No matching disease found based on symptoms."

    description, precautions = get_disease_info(predicted_disease)

    response = f"""
**Predicted Disease:** {predicted_disease}

**Description:** {description}

**Precautions:**
"""
    for i, item in enumerate(precautions, start=1):
        response += f"- {item}\n"

    return response

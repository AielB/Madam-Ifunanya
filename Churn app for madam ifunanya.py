## Six key steps in building a web app:
# 1. Import required libraries
# 2. Load your trained machine learning model
# 3. Write a function that will make the prediction
# 4. Build your Streamlit interface
# 5. Set up prediction button
# 6. Run the web app

import os
import pickle          # Helps load the trained model / scaler / column list
import numpy as np     # Convert user data to numpy array
import pandas as pd    # Build the single-row feature frame in the right column order
import streamlit as st # Major library: it helps us build the web app


# ---------------------------------------------------------
# Step 1 & 2: Load your trained machine learning model
# ---------------------------------------------------------
# Three artifacts saved by the last cell of the notebook (Ifu.ipynb):
#   model.sav          -> the final selected model (Random Forest, tuned)
#   scaler.sav         -> the SAME StandardScaler fitted on x_train's numeric columns
#   model_columns.sav  -> exact training column order (43 features, after encoding)
load_model = pickle.load(open('model.sav', 'rb'))            # rb = read binary
load_scaler = pickle.load(open('scaler.sav', 'rb'))
model_columns = pickle.load(open('model_columns.sav', 'rb'))

# Same order as numeric_cols in the notebook (the scaler depends on it)
NUMERIC_COLS = ['tenure', 'monthlycharges', 'totalcharges', 'seniorcitizen']


# ---------------------------------------------------------
# Step 3: Write a function that will make the prediction
# ---------------------------------------------------------
def churn_prediction(raw_input):
    """
    raw_input: dict of the customer's raw field values, e.g.
        {'gender': 'Male', 'tenure': 12, 'contract': 'One year', ...}

    Rebuilds the exact encoding used in training (0/1 maps, one-hot columns,
    tenure group, StandardScaler on the numeric columns), aligns to
    model_columns, then predicts.
    """
    row = {col: 0 for col in model_columns}

    # Binary-mapped fields
    row['gender'] = 1 if raw_input['gender'] == 'Male' else 0
    for col in ['partner', 'dependents', 'phoneservice', 'paperlessbilling']:
        row[col] = 1 if raw_input[col] == 'Yes' else 0

    # Numeric fields (scaled below)
    for col in NUMERIC_COLS:
        row[col] = raw_input[col]

    # Tenure group, using the same bins as the notebook
    if raw_input['tenure'] <= 12:
        tenure_group = '0-12 months'
    elif raw_input['tenure'] <= 36:
        tenure_group = '13-36 months'
    else:
        tenure_group = '37+ months'

    # One-hot fields: flip the single matching dummy column to 1
    one_hot = {col: raw_input[col] for col in [
        'multiplelines', 'internetservice', 'onlinesecurity', 'onlinebackup',
        'deviceprotection', 'techsupport', 'streamingtv', 'streamingmovies',
        'contract', 'paymentmethod']}
    one_hot['tenure_group'] = tenure_group

    for prefix, value in one_hot.items():
        dummy_col = f"{prefix}_{value}"
        if dummy_col not in row:
            raise ValueError(f'Column not found in model_columns: {dummy_col}')
        row[dummy_col] = 1

    # Build a single-row DataFrame in the EXACT training column order
    input_df = pd.DataFrame([row])[model_columns]

    input_df[NUMERIC_COLS] = input_df[NUMERIC_COLS].astype(float)

    # Scale the numeric columns with the SAME fitted scaler used in training
    input_df[NUMERIC_COLS] = load_scaler.transform(input_df[NUMERIC_COLS])

    # Make prediction using the loaded model
    prediction = load_model.predict(input_df)
    probability = load_model.predict_proba(input_df)[0, 1]

    # Return result message
    ## Writing a conditional statement for our prediction
    if prediction[0] == 0:
        return f'This customer is predicted to be RETAINED (churn probability: {probability:.1%})', probability
    else:
        return f'This customer is predicted to CHURN (churn probability: {probability:.1%})', probability


# ---------------------------------------------------------
# Step 4: Build your Streamlit interface
# ---------------------------------------------------------
def main():
    # Set page configuration
    st.set_page_config(page_title="Telecom Churn Prediction App", page_icon="📱", layout="wide")

    # Churn web app heading
    st.title('📱 Telecom Customer Churn Predictor')
    st.write("Fill in the customer details below to check churn risk.")

    # Using 3 columns for inputs
    col1, col2, col3 = st.columns(3)

    # ----------------------------- Column One: Customer details
    with col1:
        st.subheader("Customer Profile")
        gender = st.selectbox('Gender', options=['Male', 'Female'])
        seniorcitizen = st.selectbox('Senior Citizen', options=['No', 'Yes'])
        partner = st.selectbox('Partner', options=['No', 'Yes'])
        dependents = st.selectbox('Dependents', options=['No', 'Yes'])

    # ----------------------------- Column Two: Account details
    with col2:
        st.subheader("Account Info")
        tenure = st.number_input('Tenure (months)', min_value=0, max_value=240, value=24, step=1)
        contract = st.selectbox('Contract', options=['Month-to-month', 'One year', 'Two year'])
        paperlessbilling = st.selectbox('Paperless Billing', options=['No', 'Yes'])
        paymentmethod = st.selectbox('Payment Method', options=[
            'Electronic check', 'Mailed check',
            'Bank transfer (automatic)', 'Credit card (automatic)'])

    # ----------------------------- Column Three: Charges
    with col3:
        st.subheader("Charges")
        monthlycharges = st.number_input('Monthly Charges', min_value=0.0, value=70.0, step=1.0)
        totalcharges = st.number_input('Total Charges', min_value=0.0, value=1680.0, step=10.0)

    st.markdown("---")

    # Second row of columns for services
    col4, col5, col6 = st.columns(3)

    with col4:
        st.subheader("Phone & Internet")
        phoneservice = st.selectbox('Phone Service', options=['Yes', 'No'])
        if phoneservice == 'Yes':
            multiplelines = st.selectbox('Multiple Lines', options=['No', 'Yes'])
        else:
            multiplelines = 'No phone service'
        internetservice = st.selectbox('Internet Service', options=['DSL', 'Fiber optic', 'No'])

    # Internet add-ons only apply when the customer has internet
    def addon(label):
        if internetservice == 'No':
            return st.selectbox(label, options=['No internet service'], disabled=True)
        return st.selectbox(label, options=['No', 'Yes'])

    with col5:
        st.subheader("Protection & Support")
        onlinesecurity = addon('Online Security')
        onlinebackup = addon('Online Backup')
        deviceprotection = addon('Device Protection')
        techsupport = addon('Tech Support')

    with col6:
        st.subheader("Streaming")
        streamingtv = addon('Streaming TV')
        streamingmovies = addon('Streaming Movies')

    # ---------------------------------------------------------
    # Step 5: Set up prediction button & handle errors
    # ---------------------------------------------------------
    st.markdown("---")
    if st.button('Check Customer Churn Risk', use_container_width=True):
        if load_model is None:
            st.error("Model is not loaded. Please make sure model.sav exists.")
            return

        try:
            raw_input = {
                'gender': gender,
                'seniorcitizen': 1 if seniorcitizen == 'Yes' else 0,
                'partner': partner,
                'dependents': dependents,
                'tenure': tenure,
                'phoneservice': phoneservice,
                'multiplelines': multiplelines,
                'internetservice': internetservice,
                'onlinesecurity': onlinesecurity,
                'onlinebackup': onlinebackup,
                'deviceprotection': deviceprotection,
                'techsupport': techsupport,
                'streamingtv': streamingtv,
                'streamingmovies': streamingmovies,
                'contract': contract,
                'paperlessbilling': paperlessbilling,
                'paymentmethod': paymentmethod,
                'monthlycharges': monthlycharges,
                'totalcharges': totalcharges,
            }

            # Call prediction function from Step 3
            Result, probability = churn_prediction(raw_input)

            # Display prediction result
            if 'RETAINED' in Result:
                st.success(Result)
            else:
                st.error(Result)

            st.progress(float(min(max(probability, 0.0), 1.0)))

            if probability >= 0.70:
                st.info("**Recommended action:** Prioritise this customer for immediate retention action.")
            elif probability >= 0.40:
                st.info("**Recommended action:** Monitor the customer and consider a targeted retention offer.")
            else:
                st.info("**Recommended action:** Continue normal engagement and monitor future behaviour.")

        except ValueError as ve:
            st.error(f'ValueError (Check feature shape): {ve}')
        except Exception as e:
            st.error(f'Error: {e}')


# ---------------------------------------------------------
# Step 6: Run the web app
# ---------------------------------------------------------
if __name__ == '__main__':
    main()

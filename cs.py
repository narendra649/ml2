
import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# -------------------------------
# Step 1: Create Sample Dataset
# -------------------------------
data = {
    'Age': [25,30,35,40,45,50,23,27,33,48,52,46,29,31,37,42],
    'Salary': [20000,30000,40000,50000,60000,70000,25000,27000,35000,65000,72000,68000,31000,33000,42000,52000],
    'Purchased': [0,0,1,1,1,1,0,0,1,1,1,1,0,0,1,1]
}

df = pd.DataFrame(data)

# -------------------------------
# Step 2: Split Data
# -------------------------------
X = df[['Age', 'Salary']]
y = df['Purchased']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# -------------------------------
# Step 3: Train Model
# -------------------------------
model = LogisticRegression()
model.fit(X_train, y_train)

# -------------------------------
# Step 4: Streamlit UI
# -------------------------------
st.title("🛒 Customer Purchase Prediction App")

st.write("Enter customer details:")

age = st.slider("Age", 25, 60)
salary = st.slider("Salary", 20000, 100000)

# -------------------------------
# Step 5: Prediction
# -------------------------------
if st.button("Predict"):
    prediction = model.predict([[age, salary]])

    if prediction[0] == 1:
        st.success("✅ Customer WILL BUY the product")
    else:
        st.error("❌ Customer will NOT BUY")

# -------------------------------
# Step 6: Model Accuracy
# -------------------------------
accuracy = model.score(X_test, y_test)
st.write(f"Model Accuracy: {accuracy:.2f}")
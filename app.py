import streamlit as st
import pandas as pd
from pathlib import Path
from io import StringIO
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


st.set_page_config(page_title="HelpDesk AI", page_icon="📩")

st.title("HelpDesk AI")
st.write(
    "Enter a support request below. This AI model predicts whether "
    "the request is about Technology, Billing, or Account Access."
)

st.info(
    "Classroom prototype trained on fictional examples. Predictions may "
    "be incorrect. Unrelated requests may still receive a category."
)

# Find the CSV file in the same folder as this program
folder = Path(__file__).parent
csv_path = folder / "tickets.csv"

if not csv_path.exists():
    st.error(
        "The file tickets.csv is missing. Place it in the same folder "
        "as app.py."
    )
    st.stop()

# Read the CSV contents
try:
    csv_contents = csv_path.read_text(encoding="utf-8")
    data = pd.read_csv(StringIO(csv_contents))
except Exception:
    st.error("The CSV file could not be read. Check its formatting.")
    st.stop()

# Validate the dataset
required_columns = {"request", "category"}

if not required_columns.issubset(data.columns):
    st.error("The CSV must contain the request and category columns.")
    st.stop()

if data[list(required_columns)].isnull().any().any():
    st.error("The CSV contains missing values. Please fix the data.")
    st.stop()

if (data["request"].astype(str).str.strip() == "").any():
    st.error("Some requests are blank. Please fix the data.")
    st.stop()

if (data["category"].astype(str).str.strip() == "").any():
    st.error("Some categories are blank. Please fix the data.")
    st.stop()

expected_counts = {
    "Technology": 30,
    "Billing": 30,
    "Account Access": 30
}

actual_counts = data["category"].value_counts().to_dict()

if len(data) != 90 or actual_counts != expected_counts:
    st.error(
        "Invalid dataset. It must contain exactly 90 requests, "
        "with 30 in each category: Technology, Billing, "
        "and Account Access."
    )
    st.stop()

# Cache model training and evaluation using the CSV contents
@st.cache_data
def train_and_evaluate(csv_contents):
    dataset = pd.read_csv(StringIO(csv_contents))

    X = dataset["request"]
    y = dataset["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression())
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    return model, accuracy, len(X_test)


model, accuracy, test_size = train_and_evaluate(csv_contents)

# Display dataset information
st.subheader("Dataset Information")

st.write("Total requests:", len(data))

st.write("Requests per category:")

st.dataframe(
    data["category"].value_counts().rename_axis("Category").reset_index(
        name="Count"
    ),
    hide_index=True
)

st.metric("Test Accuracy", f"{accuracy:.2%}")
st.metric("Test Examples", test_size)

st.caption(
    "Accuracy measures performance on fictional test data. "
    "It does not represent the confidence of an individual prediction."
)

# Request input
st.subheader("Classify a Support Request")

request = st.text_area(
    "Describe your problem:",
    height=180,
    placeholder="Example: My computer keeps freezing..."
)

if st.button("Classify Request", type="primary"):
    if not request.strip():
        st.warning("Please enter a support request first.")
    else:
        prediction = model.predict([request.strip()])[0]

        st.success("Predicted Category")

        st.subheader(prediction)

# Example requests
st.subheader("Example Requests")

st.markdown("""
- **Technology:** My computer keeps freezing.
- **Billing:** I was charged twice this month.
- **Account Access:** I forgot my password.
""")

# Explanation
st.subheader("How It Works")

st.write("""
1. The app loads 90 fictional support requests.
2. The data is split into training and testing groups.
3. The AI learns patterns in the words used in each category.
4. You enter a new request.
5. The model predicts which category best matches your request.
""")

st.caption(
    "Classroom prototype trained on fictional examples. Predictions may "
    "be incorrect. Unrelated requests may still receive a category."
)
import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# STEP 1: Create Dataset
# -----------------------------

data = {
    "email": [

        # Phishing Emails
        "Your bank account is suspended. Click here to verify http://fakebank.com",
        "Congratulations! You won a free iPhone. Claim now",
        "Urgent: Update your password immediately",
        "Verify your PayPal account now",
        "Click this link to get free rewards",
        "Your account has been hacked. Login now",
        "You have won lottery money",
        "Free Netflix subscription click now",
        "Security alert! Verify your account",
        "Claim your free gift card today",

        # Safe Emails
        "Meeting scheduled tomorrow at 10 AM",
        "Please find the project report attached",
        "Let's have lunch this weekend",
        "Happy birthday! Have a great day",
        "Can we reschedule the meeting?",
        "Your Amazon order has been delivered",
        "Team meeting notes attached",
        "Reminder for your doctor appointment",
        "Invoice for your recent purchase",
        "Thank you for your support"
    ],

    # phishing = 1, safe = 0
    "label": [
        1,1,1,1,1,1,1,1,1,1,
        0,0,0,0,0,0,0,0,0,0
    ]
}

df = pd.DataFrame(data)

# -----------------------------
# STEP 2: Feature Extraction
# -----------------------------

# Function to clean text
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\\S+", " URL ", text)  # replace URLs
    text = re.sub(r"[^a-zA-Z ]", "", text)
    return text

df["clean_email"] = df["email"].apply(clean_text)

# Convert text into numerical features
vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(df["clean_email"])
y = df["label"]

# -----------------------------
# STEP 3: Train/Test Split
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42
)

# -----------------------------
# STEP 4: Train Model
# -----------------------------

model = MultinomialNB()

model.fit(X_train, y_train)

# -----------------------------
# STEP 5: Predictions
# -----------------------------

y_pred = model.predict(X_test)

# -----------------------------
# STEP 6: Accuracy
# -----------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\\nModel Accuracy:", round(accuracy * 100, 2), "%")

# -----------------------------
# STEP 7: Classification Report
# -----------------------------

print("\\nClassification Report:\\n")
print(classification_report(y_test, y_pred))

# -----------------------------
# STEP 8: Confusion Matrix
# -----------------------------

cm = confusion_matrix(y_test, y_pred)

print("\\nConfusion Matrix:\\n")
print(cm)

# Display confusion matrix graph
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=["Safe", "Phishing"],
            yticklabels=["Safe", "Phishing"])

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Phishing Email Detection")

plt.show()

# -----------------------------
# STEP 9: Test Custom Email
# -----------------------------

print("\\n------ TEST YOUR OWN EMAIL ------")

user_email = input("Enter an email message: ")

cleaned = clean_text(user_email)

vector_input = vectorizer.transform([cleaned])

prediction = model.predict(vector_input)

if prediction[0] == 1:
    print("\\nResult: PHISHING EMAIL")
else:
    print("\\nResult: SAFE EMAIL")
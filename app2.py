# app.py
import streamlit as st
import pickle
import numpy as np
import matplotlib.pyplot as plt
import re
from urllib.parse import urlparse
from io import BytesIO
import base64
from fpdf import FPDF
import warnings
import json
import hashlib
import os

warnings.filterwarnings("ignore")
plt.rcParams.update({'font.size': 8})

# ==============
# CONFIG
# ==============
USER_DB_FILE = "users.json"


def load_users():
    if os.path.exists(USER_DB_FILE):
        with open(USER_DB_FILE, "r") as f:
            try:
                return json.load(f)
            except Exception:
                return {}
    return {}


def save_users(users):
    with open(USER_DB_FILE, "w") as f:
        json.dump(users, f, indent=4)


def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def register_user(username: str, password: str, full_name: str):
    users = load_users()
    if username in users:
        return False, "Username already exists."
    users[username] = {
        "full_name": full_name.strip(),
        "password": hash_password(password)
    }
    save_users(users)
    return True, "Registration successful. You may now log in."


def login_user(username: str, password: str):
    users = load_users()
    if username in users and users[username]["password"] == hash_password(password):
        return True, users[username]["full_name"]
    return False, None


# ==============
# LOAD MODEL
# ==============
with open('phishing_model.pkl', 'rb') as f:
    tf, model = pickle.load(f)

# ==============
# UTILITY / REPORTS (your original functions)
# ==============


def create_safety_meter(value, color):
    fig, ax = plt.subplots(figsize=(5, 1))
    ax.barh([" "], [value], color=color, height=0.3)
    ax.set_xlim(0, 1)
    ax.axis('off')
    plt.tight_layout()
    buf = BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', transparent=True)
    plt.close(fig)
    return base64.b64encode(buf.getbuffer()).decode()


def generate_bar_plot(top_features):
    if not top_features:
        return None
    words, scores = zip(*top_features)
    fig, ax = plt.subplots()
    # Keep color logic same as before
    colors = ['#ff4b4b' if s > 0 else '#4bb543' for s in scores]
    ax.barh(words, scores, color=colors)
    ax.invert_yaxis()
    ax.set_xlabel("Importance Score")
    ax.set_title("Top Influential Words")
    fig.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf


def generate_pdf_report(result, confidence, top_features, indicators):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)

    clean_result = "Phishing Email" if "Phishing" in result else "Legitimate Email"
    # set color based on result
    if "Phishing" in clean_result:
        pdf.set_text_color(220, 50, 50)
    else:
        pdf.set_text_color(50, 150, 50)
    pdf.cell(200, 10, txt=f"Result: {clean_result}", ln=True)

    pdf.set_text_color(0, 0, 0)
    pdf.cell(200, 10, txt=f"Confidence: {confidence*100:.2f}%", ln=True)

    pdf.cell(200, 10, txt="Top Features:", ln=True)
    for word, score in top_features:
        pdf.cell(200, 8, txt=f"{word}: {score:.4f}", ln=True)

    pdf.cell(200, 10, txt="Threat Indicators:", ln=True)
    for k, v in indicators.items():
        pdf.cell(200, 8, txt=f"{k}: {v}", ln=True)

    return bytes(pdf.output(dest='S'))


# ==============
# STREAMLIT APP
# ==============
st.set_page_config(page_title="PhishGuard AI 🛡️", layout="wide")

# initialize session state flags
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "full_name" not in st.session_state:
    st.session_state.full_name = ""
if "just_registered" not in st.session_state:
    st.session_state.just_registered = False

# Sidebar: if logged in, show logout; else show menu
st.sidebar.title("Menu")
if st.session_state.logged_in:
    if st.sidebar.button("🔓 Logout"):
        st.session_state.logged_in = False
        st.session_state.full_name = ""
        st.rerun()
    st.sidebar.markdown(f"**Logged in as:** {st.session_state.full_name}")
    # direct to App (no user choice needed)
    show_app = True
else:
    menu_choice = st.sidebar.selectbox("Choose", ["Login", "Register"])
    show_app = False

# --- Registration ---
if not st.session_state.logged_in and not show_app and menu_choice == "Register":
    st.title("Create an account")
    with st.form("register_form"):
        full_name = st.text_input("Full name")
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        password2 = st.text_input("Confirm password", type="password")
        submit_reg = st.form_submit_button("Register")

    if submit_reg:
        if not (full_name and username and password and password2):
            st.warning("Please fill all fields.")
        elif password != password2:
            st.error("Passwords do not match.")
        else:
            success, msg = register_user(
                username.strip(), password, full_name.strip())
            if success:
                st.success(msg)
                st.session_state.just_registered = True
                st.info("You can now log in using the Login menu.")
            else:
                st.error(msg)

# --- Login ---
if not st.session_state.logged_in and not show_app and menu_choice == "Login":
    st.title("Login to Your Account")
    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submit_login = st.form_submit_button("Login")

    if submit_login:
        ok, full_name = login_user(username.strip(), password)
        if ok:
            st.success(f"Welcome {full_name}!")
            st.session_state.logged_in = True
            st.session_state.full_name = full_name
            # redirect to dashboard immediately
            st.rerun()
        else:
            st.error("Invalid username or password.")

# --- Main App (Dashboard) ---
if st.session_state.logged_in:
    st.title("PhishGuard AI 🕵️‍♂️")
    st.markdown(f"Welcome, **{st.session_state.full_name}** 👋")
    st.markdown("Detect phishing emails with Machine Learning ⚔️")

    with st.expander("📘 How It Works"):
        st.markdown("""
        1. Paste or upload an email.
        2. The system uses a trained ML model to classify the email.
        3. Extracts key features and security threats.
        4. Presents visual explanations and downloadable PDF reports.
        """)

    email_text = st.text_area("📩 Paste the email content:", height=200)
    uploaded_file = st.file_uploader("Or upload a .txt file", type=["txt"])

    if uploaded_file is not None:
        try:
            email_text = uploaded_file.read().decode("utf-8")
        except Exception:
            # fallback
            email_text = uploaded_file.getvalue().decode("utf-8")

    if st.button("🔍 Analyze Email"):
        if not email_text or not email_text.strip():
            st.warning("Please enter or upload email content.")
        else:
            X_input = tf.transform([email_text])

            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(X_input)[0]
                confidence = float(np.max(proba))
                prediction = int(np.argmax(proba))
            else:
                prediction = int(model.predict(X_input)[0])
                confidence = 1.0

            result = "🛑 Phishing Email" if prediction == 0 else "✅ Legitimate Email"
            color = "#ff4b4b" if prediction == 0 else "#4bb543"
            safety_level = 1 - confidence if prediction == 1 else confidence

            links = re.findall(r'https?://\S+', email_text)
            indicators = {
                "Suspicious Links": len(links),
                "Urgency Keywords": len(re.findall(r"\burgent\b", email_text, re.IGNORECASE)),
                "Generic Greetings": any(x in email_text.lower() for x in ["dear user", "valued customer"]),
                "Misspelled Domains": sum(1 for link in links if any(c.isupper() for c in urlparse(link).netloc))
            }

            col1, col2 = st.columns(2)

            with col1:
                st.markdown(
                    f"<h2 style='color:{color};'>{result}</h2>", unsafe_allow_html=True)
                st.progress(confidence)
                st.markdown(f"**Confidence:** `{confidence * 100:.2f}%`")

                st.markdown("### 🔑 Key Features")
                try:
                    if hasattr(model, 'coef_'):
                        coefficients = model.coef_[0]
                        features = tf.get_feature_names_out()
                        top_features = sorted(
                            zip(features, coefficients), key=lambda x: abs(x[1]), reverse=True)[:10]
                    elif hasattr(model, 'feature_importances_'):
                        importances = model.feature_importances_
                        features = tf.get_feature_names_out()
                        top_features = sorted(
                            zip(features, importances), key=lambda x: x[1], reverse=True)[:10]
                    else:
                        top_features = []

                    if top_features:
                        img_buf = generate_bar_plot(top_features)
                        if img_buf:
                            st.image(
                                img_buf, caption="Top Feature Importance", use_container_width=True)

                except Exception as e:
                    st.warning(f"Feature extraction failed: {str(e)}")
                    top_features = []

                # PDF download
                pdf_bytes = generate_pdf_report(
                    result, confidence, top_features, indicators)
                b64_pdf = base64.b64encode(pdf_bytes).decode()
                href = f'<a href="data:application/octet-stream;base64,{b64_pdf}" download="phishguard_report.pdf">📄 Download PDF Report</a>'
                st.markdown(href, unsafe_allow_html=True)

            with col2:
                st.markdown("### 🔒 Security Analysis")
                st.markdown(f"#### 🔗 Detected Links ({len(links)})")
                if links:
                    for link in links:
                        st.write("•", urlparse(link).netloc)
                else:
                    st.write("No links found")

                st.markdown("#### 🎮 Email Safety Meter")
                safety_meter_img = create_safety_meter(safety_level, color)
                st.image(
                    f"data:image/png;base64,{safety_meter_img}", use_container_width=True)

                st.markdown("#### 📊 Threat Breakdown")
                for k, v in indicators.items():
                    st.write(f"**{k}:** {v}")

    st.markdown("---")
    st.caption("Created with ❤️ by your AI Assistant. Stay safe online!")

# If not logged in and user didn't choose anything show a friendly landing message
if not st.session_state.logged_in and (not show_app):
    st.markdown("---")
    st.info(
        "Please register or log in from the sidebar to access the PhishGuard dashboard.")

# import streamlit as st
# import pickle
# import numpy as np
# import matplotlib.pyplot as plt
# import re
# from urllib.parse import urlparse
# from io import BytesIO
# import base64
# from fpdf import FPDF
# import warnings
# import json
# import hashlib
# import os

# warnings.filterwarnings("ignore")
# plt.rcParams.update({'font.size': 8})

# # ===============================
# # CONFIG
# # ===============================
# USER_DB_FILE = "users.json"

# def load_users():
#     if os.path.exists(USER_DB_FILE):
#         with open(USER_DB_FILE, "r") as f:
#             return json.load(f)
#     return {}

# def save_users(users):
#     with open(USER_DB_FILE, "w") as f:
#         json.dump(users, f, indent=4)

# def hash_password(password):
#     return hashlib.sha256(password.encode()).hexdigest()

# # ===============================
# # AUTH FUNCTIONS
# # ===============================
# def register_user(username, password, full_name):
#     users = load_users()
#     if username in users:
#         return False, "Username already exists!"
#     users[username] = {
#         "full_name": full_name,
#         "password": hash_password(password)
#     }
#     save_users(users)
#     return True, "Registration successful! Please log in."

# def login_user(username, password):
#     users = load_users()
#     if username in users and users[username]["password"] == hash_password(password):
#         return True, users[username]["full_name"]
#     return False, None

# # ===============================
# # HELPER FUNCTIONS (From your code)
# # ===============================
# def create_safety_meter(value, color):
#     fig, ax = plt.subplots(figsize=(5, 1))
#     ax.barh([" "], [value], color=color, height=0.3)
#     ax.set_xlim(0, 1)
#     ax.axis('off')
#     plt.tight_layout()
#     buf = BytesIO()
#     plt.savefig(buf, format='png', bbox_inches='tight', transparent=True)
#     plt.close(fig)
#     return base64.b64encode(buf.getbuffer()).decode()

# def generate_bar_plot(top_features):
#     words, scores = zip(*top_features)
#     fig, ax = plt.subplots()
#     colors = ['#ff4b4b' if s > 0 else '#4bb543' for s in scores]
#     ax.barh(words, scores, color=colors)
#     ax.invert_yaxis()
#     ax.set_xlabel("Importance Score")
#     ax.set_title("Top Influential Words")
#     fig.tight_layout()
#     buf = BytesIO()
#     fig.savefig(buf, format="png")
#     plt.close(fig)
#     return buf

# def generate_pdf_report(result, confidence, top_features, indicators):
#     pdf = FPDF()
#     pdf.add_page()
#     pdf.set_font("Arial", size=12)

#     clean_result = "Phishing Email" if "Phishing" in result else "Legitimate Email"
#     pdf.set_text_color(220, 50, 50) if "Phishing" in clean_result else pdf.set_text_color(50, 150, 50)
#     pdf.cell(200, 10, txt=f"Result: {clean_result}", ln=True)

#     pdf.set_text_color(0, 0, 0)
#     pdf.cell(200, 10, txt=f"Confidence: {confidence*100:.2f}%", ln=True)

#     pdf.cell(200, 10, txt="Top Features:", ln=True)
#     for word, score in top_features:
#         pdf.cell(200, 10, txt=f"{word}: {score:.4f}", ln=True)

#     pdf.cell(200, 10, txt="Threat Indicators:", ln=True)
#     for k, v in indicators.items():
#         pdf.cell(200, 10, txt=f"{k}: {v}", ln=True)

#     return bytes(pdf.output(dest='S'))

# # ===============================
# # LOAD MODEL
# # ===============================
# with open('phishing_model.pkl', 'rb') as f:
#     tf, model = pickle.load(f)

# # ===============================
# # APP
# # ===============================
# st.set_page_config(page_title="PhishGuard AI 🛡️", layout="wide")

# if "logged_in" not in st.session_state:
#     st.session_state.logged_in = False
# if "full_name" not in st.session_state:
#     st.session_state.full_name = ""

# # LOGIN & REGISTER UI
# menu = ["Login", "Register"] if not st.session_state.logged_in else ["Logout", "App"]
# choice = st.sidebar.selectbox("Menu", menu)

# if choice == "Register" and not st.session_state.logged_in:
#     st.subheader("Create New Account")
#     full_name = st.text_input("Full Name")
#     username = st.text_input("Username")
#     password = st.text_input("Password", type="password")
#     if st.button("Register"):
#         if full_name and username and password:
#             success, msg = register_user(username, password, full_name)
#             if success:
#                 st.success(msg)
#             else:
#                 st.error(msg)
#         else:
#             st.warning("Please fill all fields.")

# elif choice == "Login" and not st.session_state.logged_in:
#     st.subheader("Login to Your Account")
#     username = st.text_input("Username")
#     password = st.text_input("Password", type="password")
#     if st.button("Login"):
#         success, full_name = login_user(username, password)
#         if success:
#             st.session_state.logged_in = True
#             st.session_state.full_name = full_name
#             st.success(f"Welcome {full_name}!")
#         else:
#             st.error("Invalid username or password.")

# elif choice == "Logout" and st.session_state.logged_in:
#     st.session_state.logged_in = False
#     st.session_state.full_name = ""
#     st.success("You have been logged out.")

# # MAIN APP (Protected)
# if st.session_state.logged_in and choice == "App":
#     st.title("PhishGuard AI 🕵️‍♂️")
#     st.markdown(f"Welcome, **{st.session_state.full_name}** 👋")
#     st.markdown("Detect phishing emails with Machine Learning ⚔️")

#     with st.expander("📘 How It Works"):
#         st.markdown("""
#         1. Paste or upload an email.
#         2. The system uses a trained ML model to classify the email.
#         3. Extracts key features and security threats.
#         4. Presents visual explanations and downloadable PDF reports.
#         """)

#     email_text = st.text_area("📩 Paste the email content:", height=200)
#     uploaded_file = st.file_uploader("Or upload a .txt file", type=["txt"])

#     if uploaded_file:
#         email_text = uploaded_file.read().decode("utf-8")

#     if st.button("🔍 Analyze Email"):
#         if not email_text.strip():
#             st.warning("Please enter or upload email content.")
#         else:
#             X_input = tf.transform([email_text])

#             if hasattr(model, "predict_proba"):
#                 proba = model.predict_proba(X_input)[0]
#                 confidence = np.max(proba)
#                 prediction = np.argmax(proba)
#             else:
#                 prediction = model.predict(X_input)[0]
#                 confidence = 1.0

#             result = "🛑 Phishing Email" if prediction == 0 else "✅ Legitimate Email"
#             color = "#ff4b4b" if prediction == 0 else "#4bb543"
#             safety_level = 1 - confidence if prediction == 1 else confidence

#             links = re.findall(r'https?://\S+', email_text)
#             indicators = {
#                 "Suspicious Links": len(links),
#                 "Urgency Keywords": len(re.findall(r"\burgent\b", email_text, re.IGNORECASE)),
#                 "Generic Greetings": any(x in email_text.lower() for x in ["dear user", "valued customer"]),
#                 "Misspelled Domains": sum(1 for link in links if any(c.isupper() for c in urlparse(link).netloc))
#             }

#             col1, col2 = st.columns(2)

#             with col1:
#                 st.markdown(f"<h2 style='color:{color};'>{result}</h2>", unsafe_allow_html=True)
#                 st.progress(confidence)
#                 st.markdown(f"**Confidence:** `{confidence * 100:.2f}%`")

#                 st.markdown("### 🔑 Key Features")
#                 try:
#                     if hasattr(model, 'coef_'):
#                         coefficients = model.coef_[0]
#                         features = tf.get_feature_names_out()
#                         top_features = sorted(zip(features, coefficients), key=lambda x: abs(x[1]), reverse=True)[:10]
#                     elif hasattr(model, 'feature_importances_'):
#                         importances = model.feature_importances_
#                         features = tf.get_feature_names_out()
#                         top_features = sorted(zip(features, importances), key=lambda x: x[1], reverse=True)[:10]
#                     else:
#                         top_features = []

#                     if top_features:
#                         st.image(generate_bar_plot(top_features), caption="Top Feature Importance", use_container_width=True)

#                 except Exception as e:
#                     st.warning(f"Feature extraction failed: {str(e)}")

#                 pdf_bytes = generate_pdf_report(result, confidence, top_features, indicators)
#                 b64_pdf = base64.b64encode(pdf_bytes).decode()
#                 href = f'<a href="data:application/octet-stream;base64,{b64_pdf}" download="phishguard_report.pdf">📄 Download PDF Report</a>'
#                 st.markdown(href, unsafe_allow_html=True)

#             with col2:
#                 st.markdown("### 🔒 Security Analysis")
#                 st.markdown(f"#### 🔗 Detected Links ({len(links)})")
#                 if links:
#                     for link in links:
#                         st.write("•", urlparse(link).netloc)
#                 else:
#                     st.write("No links found")

#                 st.markdown("#### 🎮 Email Safety Meter")
#                 safety_meter_img = create_safety_meter(safety_level, color)
#                 st.image(f"data:image/png;base64,{safety_meter_img}", use_container_width=True)

#                 st.markdown("#### 📊 Threat Breakdown")
#                 for k, v in indicators.items():
#                     st.write(f"**{k}:** {v}")

#     st.markdown("---")
#     st.caption("Created with ❤️ by your AI Assistant. Stay safe online!")

"""Start the web app with: streamlit run Home.py"""

import streamlit as st

st.set_page_config(page_title="BSD3513 Lab 6 | MLOps", layout="wide")

st.navigation(
    {
        "Overview": [st.Page("views/overview.py", title="Home", default=True)],
        "Use your own data": [
            st.Page("views/regression.py", title="Regression"),
            st.Page("views/classification.py", title="Classification"),
            st.Page("views/clustering.py", title="Clustering"),
        ],
    }
).run()

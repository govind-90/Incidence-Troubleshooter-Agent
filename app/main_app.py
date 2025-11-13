"""
Streamlit UI for the Generative Incidence Troubleshooter
Integrates with run_agent_loop() from src.agents.agent_loop
"""

import os
import sys

# Compute absolute path to the project root (where src/ resides)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import streamlit as st
from dotenv import load_dotenv
from src.agents.agent_loop import run_agent_loop
from src.services.feedback_service import save_feedback

# Load environment variables (.env for GEMINI_API_KEY, etc.)
load_dotenv()

st.set_page_config(
    page_title="Incidence Troubleshooter Agent",
    page_icon="",
    layout="wide"
)

# ----------------------------------------------------------------------
# UI HEADER
# ----------------------------------------------------------------------
st.title("Generative Incidence Troubleshooter")
st.markdown("""
This tool analyzes new incidents in your e-commerce system using AI agents.
It retrieves past troubleshooting reports, proposes a resolution, critiques it, 
and iteratively refines the output.

**Tech Stack:** LangChain | Gemini Flash | Chroma DB | HuggingFace Embeddings
""")

# ----------------------------------------------------------------------
# INPUTS
# ----------------------------------------------------------------------
# Initialize session state keys
if "output" not in st.session_state:
    st.session_state.output = None
if "show_feedback" not in st.session_state:
    st.session_state.show_feedback = False
if "latest_query" not in st.session_state:
    st.session_state.latest_query = ""
    
with st.sidebar:
    st.header("Configuration")
    k_value = st.slider("Top K (Similar Incidents to Retrieve)", min_value=1, max_value=10, value=5)
    iterations = st.slider("Number of Refinement Iterations", min_value=1, max_value=5, value=2)
    st.markdown("---")
    st.caption("Defaults → k = 5 , iterations = 2")

st.subheader("Enter a New Incident Query")
user_query = st.text_area(
    "Describe the issue (e.g., *Checkout API timing out during flash sale*)",
    height=120,
    placeholder="Type or paste your incident query here..."
)

# ----------------------------------------------------------------------
# RUN PIPELINE
# ----------------------------------------------------------------------
if st.button("Run Troubleshooter"):
    if not user_query.strip():
        st.warning("Please enter a valid incident query.")
        st.stop()

    with st.spinner("Running Resolver and Critique Agents ..."):
        try:
            output_text = run_agent_loop(user_query, k=k_value, iterations=iterations)
            # Save into session_state so UI does not disappear
            st.session_state.output = output_text
            st.session_state.latest_query = user_query
            st.session_state.show_feedback = True
            if st.session_state.output:
                st.success("✅ Troubleshooter Completed")
                st.markdown(st.session_state.output)
        except Exception as e:
            st.error(f"Error occurred: {str(e)}")
# FEEDBACK FORM (only after run)
# -------------------------------------------------------
if st.session_state.show_feedback:

    st.subheader("Rate this Resolution")
    rating = st.slider("Rating (1 = bad, 5 = excellent)", 1, 5, 3, key="rating_slider")
    comments = st.text_area("Additional Feedback (optional):", key="feedback_box")

    if st.button("Submit Feedback"):
        save_feedback(
            query=st.session_state.latest_query,
            resolution=str(st.session_state.output or ""),
            critique="",     # Optional to include critique separately
            rating=rating,
            comments=comments,
        )
        st.success("🙏 Thank you! Your feedback has been recorded.")

        # Reset state if you want to hide feedback form after submission:
        st.session_state.show_feedback = False 
         # Force UI refresh to apply the change
        st.rerun() 
# ----------------------------------------------------------------------
# FOOTER
# ----------------------------------------------------------------------
st.markdown("---")
st.markdown("Developed by Govind Yadav | Powered by Gemini Flash & LangChain")
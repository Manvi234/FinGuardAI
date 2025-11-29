import streamlit as st
import pandas as pd
import time
import plotly.express as px
import os
from utils.data_loader import load_transactional_data, get_preprocessing_function, get_target_column
from agents.ab_test_agent import ABTestAgent
from agents.detection_agent import DetectionAgent, get_expert_rules_function
from agents.explanation_agent import ExplanationAgent
from agents.evaluator_agent import EvaluatorAgent
from utils.llm_service import LLMService # Import the new LLMService

# --- Page Config ---
st.set_page_config(
    page_title="FinGuard-AI: Self-Optimizing Fraud Detection",
    page_icon="🤖",
    layout="wide",
)

# --- Data Loading ---
@st.cache_data
def get_all_transactional_data():
    """Loads all transactional data from CSV files."""
    return load_transactional_data()

# --- LLM Service Initialization ---
@st.cache_resource
def get_llm_service():
    """Initializes and caches the LLMService."""
    try:
        return LLMService()
    except ValueError as e:
        st.error(f"LLM Service Error: {e}. Please ensure HUGGINGFACE_TOKEN is set as an environment variable.")
        st.stop()

# --- Agent Initialization ---
def initialize_agents(selected_dataset_name, llm_service_instance):
    """Initializes all agents with dataset-specific configurations and LLM service."""
    expert_rules_func = get_expert_rules_function(selected_dataset_name)
    
    detection_variants = ["A", "B"]
    explanation_variants = ["C", "D"]
    
    agents = {
        "ab_test_detection": ABTestAgent(detection_variants),
        "ab_test_explanation": ABTestAgent(explanation_variants),
        "detection": DetectionAgent(expert_rules=expert_rules_func, llm_service=llm_service_instance),
        "explanation": ExplanationAgent(llm_service=llm_service_instance, expert_rules_func=expert_rules_func),
        "evaluator": EvaluatorAgent(),
    }
    return agents

# --- Session State Initialization ---
def initialize_session_state():
    """Initializes or resets the session state for the application."""
    if "llm_service" not in st.session_state:
        st.session_state.llm_service = get_llm_service()

    if "all_raw_data" not in st.session_state:
        st.session_state.all_raw_data = get_all_transactional_data()
        st.session_state.available_datasets = list(st.session_state.all_raw_data.keys())
        if "creditcard" in st.session_state.available_datasets:
            st.session_state.selected_dataset = "creditcard"
        elif st.session_state.available_datasets:
            st.session_state.selected_dataset = st.session_state.available_datasets[0]
        else:
            st.error("No transactional data found in the 'data/' directory.")
            st.stop()
    
    # Check if dataset has changed or if agents/data not initialized
    if ("selected_dataset" not in st.session_state) or \
       ("agents" not in st.session_state) or \
       (st.session_state.agents["detection"].expert_rules.__name__ != get_expert_rules_function(st.session_state.selected_dataset).__name__):
        
        st.session_state.agents = initialize_agents(st.session_state.selected_dataset, st.session_state.llm_service)
        
        raw_df = st.session_state.all_raw_data[st.session_state.selected_dataset].copy()
        preprocessing_func = get_preprocessing_function(st.session_state.selected_dataset)
        preprocessed_df = preprocessing_func(raw_df)
        
        target_column = get_target_column(st.session_state.selected_dataset)
        
        if target_column not in preprocessed_df.columns:
            st.error(f"Target column '{target_column}' not found in {st.session_state.selected_dataset} after preprocessing. Please check `get_target_column` or preprocessing function.")
            st.stop()

        st.session_state.data = {
            "X": preprocessed_df.drop(target_column, axis=1),
            "y": preprocessed_df[target_column]
        }
        
        # Reset simulation progress when dataset changes
        st.session_state.running = False
        st.session_state.current_index = 0
        st.session_state.transaction_history = []
        st.session_state.metrics_history = []
        st.session_state.variant_history_detection = {v: [] for v in st.session_state.agents["ab_test_detection"].variants}
        st.session_state.variant_history_explanation = {v: [] for v in st.session_state.agents["ab_test_explanation"].variants}

    if "running" not in st.session_state:
        st.session_state.running = False
    if "current_index" not in st.session_state:
        st.session_state.current_index = 0
    if "transaction_history" not in st.session_state:
        st.session_state.transaction_history = []
    if "metrics_history" not in st.session_state:
        st.session_state.metrics_history = []
    
    # Ensure variant histories are correctly initialized for the current dataset's agents
    if "variant_history_detection" not in st.session_state:
        st.session_state.variant_history_detection = {v: [] for v in st.session_state.agents["ab_test_detection"].variants}
    if "variant_history_explanation" not in st.session_state:
        st.session_state.variant_history_explanation = {v: [] for v in st.session_state.agents["ab_test_explanation"].variants}


# Initialize the app
initialize_session_state()
agents = st.session_state.agents
X = st.session_state.data["X"]
y = st.session_state.data["y"]

# --- UI Sidebar ---
st.sidebar.title("Configuration")
selected_dataset_ui = st.sidebar.selectbox(
    "Select Dataset",
    options=st.session_state.available_datasets,
    index=st.session_state.available_datasets.index(st.session_state.selected_dataset),
    key="dataset_selector"
)

if selected_dataset_ui != st.session_state.selected_dataset:
    st.session_state.selected_dataset = selected_dataset_ui
    # Trigger a rerun to re-initialize agents and data with the new dataset
    st.rerun()

st.sidebar.title("Simulation Controls")
col1, col2 = st.sidebar.columns(2)
with col1:
    if st.button("Start / Resume", key="start_resume_btn"):
        st.session_state.running = True
with col2:
    if st.button("Stop", key="stop_btn"):
        st.session_state.running = False
if st.sidebar.button("Reset Simulation", key="reset_btn"):
    # Clear all state and re-initialize
    for key in list(st.session_state.keys()):
        if key not in ["all_raw_data", "available_datasets", "selected_dataset", "llm_service"]: # Keep data and dataset choice, and LLM service
            del st.session_state[key]
    initialize_session_state()
    st.rerun()


st.sidebar.title("Simulation Progress")
current_index = st.session_state.current_index
total_transactions = len(X)
if total_transactions > 0:
    st.sidebar.progress(current_index / total_transactions)
st.sidebar.metric("Transactions Processed", f"{current_index} / {total_transactions}")


# --- Main UI ---
st.title("FinGuard-AI: Self-Optimizing Fraud Detection")

placeholder = st.empty()

def run_simulation_step():
    """Runs a single step of the simulation."""
    i = st.session_state.current_index
    if i >= len(X):
        st.session_state.running = False
        st.balloons()
        return

    # --- A/B Test Variant Selection ---
    detection_variant = agents["ab_test_detection"].choose_variant()
    explanation_variant = agents["ab_test_explanation"].choose_variant()

    # --- Process Transaction ---
    transaction = X.iloc[i]
    ground_truth = y.iloc[i]

    detection_result = agents["detection"].detect(transaction, detection_variant)
    explanation = agents["explanation"].explain(
        transaction, 
        explanation_variant, 
        detection_result, 
        st.session_state.selected_dataset # Pass selected dataset name
    )
    reward = agents["evaluator"].evaluate(detection_result, ground_truth)

    # --- Update Agents ---
    agents["ab_test_detection"].update(detection_variant, reward)
    agents["ab_test_explanation"].update(explanation_variant, 1) # Assuming all explanations are "good" for now

    # --- Store History ---
    if detection_result[0] == 1: # If flagged as fraud
        st.session_state.transaction_history.append({
            "transaction_index": i,
            "detection_variant": detection_variant,
            "explanation_variant": explanation_variant,
            "explanation": explanation,
            "ground_truth": "Fraud" if ground_truth == 1 else "Not Fraud",
        })

    metrics = agents["evaluator"].get_metrics()
    st.session_state.metrics_history.append(metrics)

    for variant in agents["ab_test_detection"].variants:
        successes = agents["ab_test_detection"].successes[variant]
        failures = agents["ab_test_detection"].failures[variant]
        st.session_state.variant_history_detection[variant].append(successes / (successes + failures + 1e-6))

    for variant in agents["ab_test_explanation"].variants:
        successes = agents["ab_test_explanation"].successes[variant]
        failures = agents["ab_test_explanation"].failures[variant]
        st.session_state.variant_history_explanation[variant].append(successes / (successes + failures + 1e-6))
    
    st.session_state.current_index += 1


# --- Display Area ---
with placeholder.container():
    # --- Metrics Display ---
    st.header(f"Live Metrics for '{st.session_state.selected_dataset}'")
    metrics_cols = st.columns(4)
    
    # Get latest metrics
    metrics = st.session_state.metrics_history[-1] if st.session_state.metrics_history else agents["evaluator"].get_metrics()

    with metrics_cols[0]:
        st.metric("Precision", f"{metrics.get('precision', 0):.2f}")
    with metrics_cols[1]:
        st.metric("False Positives", f"{metrics.get('false_positives', 0)}")
    with metrics_cols[2]:
        st.metric("Trust Metric", f"{metrics.get('trust_metric', 0):.2f}")
    with metrics_cols[3]:
        st.metric("Total Transactions", f"{metrics.get('total_transactions', 0)}")

    # --- Visualizations ---
    st.header("Performance Over Time")
    viz_cols = st.columns(2)

    with viz_cols[0]:
        st.subheader("Detection Variant Performance")
        # Check if there's any data to plot for variant A (assuming it always exists)
        if st.session_state.variant_history_detection.get("A"): 
            fig = px.line(title="Detection Variant Success Rate")
            for variant, history in st.session_state.variant_history_detection.items():
                fig.add_scatter(y=history, name=variant)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Run simulation to see detection variant performance.")


    with viz_cols[1]:
        st.subheader("Explanation Variant Performance")
        # Check if there's any data to plot for variant C (assuming it always exists)
        if st.session_state.variant_history_explanation.get("C"):
            fig = px.line(title="Explanation Variant Selection Rate")
            for variant, history in st.session_state.variant_history_explanation.items():
                fig.add_scatter(y=history, name=variant)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Run simulation to see explanation variant performance.")


    # --- Flagged Transactions ---
    st.header("Flagged Transactions")
    if st.session_state.transaction_history:
        for item in reversed(st.session_state.transaction_history[-5:]):
            with st.expander(f"Transaction {item['transaction_index']} (Detected by: {item['detection_variant']}, Explained by: {item['explanation_variant']}) - Ground Truth: {item['ground_truth']}"):
                st.write(item["explanation"])
    else:
        st.info("No transactions flagged yet. Start the simulation!")

# --- Main Simulation Control ---
if st.session_state.running:
    run_simulation_step()
    time.sleep(0.01) # Control the speed of the simulation for visual effect
    st.rerun() # Rerun the script to advance the simulation

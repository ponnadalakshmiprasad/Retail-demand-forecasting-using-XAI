# app.py (Single Page App - Removed invalid 'key' argument)

import streamlit as st
import joblib
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import datetime
import shap
import os
from glob import glob

# --- Page Config (Must be first Streamlit command) ---
st.set_page_config(
    page_title="Sales Forecaster AI",
    page_icon="🧠",
    layout="wide", # Use wide layout for dashboard feel
    initial_sidebar_state="collapsed" # Collapse sidebar as we use tabs
)

# --- Function to load and inject CSS ---
def load_css(file_name):
    try:
        with open(file_name) as f:
            st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)
    except FileNotFoundError:
        st.error(f"CSS file not found. Please create a '{file_name}' file.")

# --- Load Custom CSS ---
load_css("style.css")

# --- Load Model and SHAP Explainer ---
@st.cache_resource
def load_model_and_explainer():
    try:
        model = joblib.load('lgbm_final_model.joblib')
        model_columns = joblib.load('model_columns.joblib')
        explainer = shap.TreeExplainer(model)
        return model, model_columns, explainer
    except FileNotFoundError:
        st.error("Model files not found! Ensure .joblib files are in the root folder.")
        return None, None, None
    except Exception as e:
        st.error(f"🛑 Error loading model/explainer: {e}")
        return None, None, None

model, model_columns, explainer = load_model_and_explainer()

# --- Feature Engineering Function (unchanged) ---
def create_features_for_prediction(data):
    # (Identical to previous versions)
    try:
        final_df = pd.DataFrame(columns=model_columns)
        final_df.loc[0] = 0
        input_data = data.copy()
        
        input_data['Date'] = pd.to_datetime(input_data['Date'])
        input_data['month'] = input_data['Date'].month
        input_data['day_of_month'] = input_data['Date'].day
        input_data['day_of_year'] = input_data['Date'].dayofyear
        input_data['week_of_year'] = input_data['Date'].isocalendar().week
        input_data['day_of_week'] = input_data['Date'].dayofweek
        input_data['year'] = input_data['Date'].year
        input_data["is_wknd"] = int(input_data['Date'].weekday() >= 5)
        input_data['is_month_start'] = int(input_data['Date'].is_month_start)
        input_data['is_month_end'] = int(input_data['Date'].is_month_end)
        
        for col in ['Price', 'Discount', 'Competitor Pricing', 'Demand Forecast', 'Holiday/Promotion']:
            input_data[col] = pd.to_numeric(input_data[col], errors='coerce')

        input_data['price_after_discount'] = input_data['Price'] * (1 - input_data['Discount'] / 100)
        input_data['relative_price'] = input_data['Price'] / (input_data['Competitor Pricing'] + 0.01)

        for col, value in input_data.items():
            if col in final_df.columns:
                final_df.loc[0, col] = value
        
        for col in ['Category', 'Region', 'Weather Condition', 'Seasonality']:
            value = input_data.get(col)
            if value:
                dummy_col_name = f"{col}_{value}"
                if dummy_col_name in final_df.columns:
                    final_df.loc[0, dummy_col_name] = 1
        
        final_df['store'] = final_df['store'].astype('category')
        final_df['item'] = final_df['item'].astype('category')
        
        final_df = final_df[model_columns]
        return final_df
    except Exception as e:
        st.error(f"Error during feature engineering: {e}")
        return None

# --- SHAP Plot Function (unchanged) ---
def create_shap_plot(shap_values_obj, top_n=5):
    # (Identical to previous versions)
    feature_names = shap_values_obj.feature_names
    shap_values = shap_values_obj.values[0]
    shap_df = pd.DataFrame({'feature': feature_names, 'shap_value': shap_values})
    shap_df['abs_shap'] = shap_df['shap_value'].abs()
    shap_df = shap_df.sort_values('abs_shap', ascending=False)
    
    positive_df = shap_df[shap_df['shap_value'] > 0].head(top_n)
    negative_df = shap_df[shap_df['shap_value'] < 0].head(top_n).sort_values('shap_value', ascending=True)

    plot_df = pd.concat([positive_df, negative_df]).sort_values('shap_value', ascending=False)
    
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=plot_df['shap_value'],
        y=plot_df['feature'],
        orientation='h',
        marker_color=plot_df['shap_value'].apply(lambda x: '#00A5FF' if x > 0 else '#FF4B4B')
    ))
    
    fig.update_layout(
        title={'text': f'Top {top_n*2} Prediction Drivers', 'x':0.5, 'font': {'color': '#ffffff'}},
        xaxis_title="Impact on Sales Prediction (SHAP Value)",
        yaxis_title="Feature",
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font_color='#e0e0e0',
        yaxis={'categoryorder':'total ascending', 'tickfont': {'color': '#e0e0e0'}},
        xaxis={'tickfont': {'color': '#e0e0e0'}}
    )
    return fig

# --- Image Path Function (unchanged) ---
def find_image_path(base_filename):
    search_pattern = f"assets/{base_filename}.*"
    files_found = glob(search_pattern)
    if files_found:
        return files_found[0]
    else:
        # Don't show warning here, handle missing image in display loop
        return None

# --- Initialize Session State for History ---
if 'forecast_history' not in st.session_state:
    st.session_state.forecast_history = []

# --- Main App Layout using Tabs ---
tab1, tab2 = st.tabs(["🏠 Welcome", "🧠 AI Forecaster"])

# --- Tab 1: Welcome Page Content ---
with tab1:
    st.title("Welcome to Sales Forecaster AI 🧠")
    home_image_path = find_image_path("home_banner")
    if home_image_path:
        st.image(home_image_path, use_container_width=True)
    else:
        st.warning("Home banner image not found in assets folder.")

    st.markdown("""
    ### The Ultimate Tool for AI-Driven Demand Forecasting

    This application uses an advanced machine learning model to predict product sales *and* **explain what drives those predictions.** Our model (RMSE: **8.64**, SMAPE: **14.49%**) analyzes complex patterns to give you actionable insights.

    ---

    ### Get Started:

    Click on the **"AI Forecaster"** tab above to:
    1.  Visually select a product.
    2.  Enter market conditions and parameters.
    3.  Receive your AI-driven forecast and explanation instantly.
    """)

# --- Tab 2: AI Forecaster Content ---
with tab2:
    st.title("🧠 AI Product Forecaster")
    st.markdown("Select a product and fill in the details to generate an AI-driven forecast and explanation.")

    # --- Visual Product Selection ---
    st.subheader("1. Select a Product")
    PRODUCT_CATALOG = {
        "P0001": {"name": "Classic Grocery Basket", "category": "Groceries", "price": 33.50, "base_img_name": "p1"},
        "P0002": {"name": "Action Figure Hero", "category": "Toys", "price": 63.01, "base_img_name": "p2"},
        "P0003": {"name": "Modern Armchair", "category": "Furniture", "price": 27.99, "base_img_name": "p3"},
        "P0004": {"name": "Toy Robot", "category": "Toys", "price": 32.72, "base_img_name": "p4"},
        "P0005": {"name": "HD Webcam", "category": "Electronics", "price": 73.64, "base_img_name": "p5"}
    }
    cols = st.columns(5)
    
    if 'selected_item_id' not in st.session_state:
        st.session_state.selected_item_id = "P0001"
    
    selected_item_id = st.session_state.selected_item_id
    
    # Display products and handle selection
    for i, (item_id, details) in enumerate(PRODUCT_CATALOG.items()):
        with cols[i]:
            image_path = find_image_path(details['base_img_name'])
            container = st.container()
            if image_path:
                 # --- FIX: Removed the 'key' argument ---
                 container.image(image_path, caption=f"{details['name']} ({details['category']})")
            else:
                 container.warning(f"Img missing")
            
            if container.button(f"Select {details['name']}", key=item_id, use_container_width=True):
                 st.session_state.selected_item_id = item_id
                 st.rerun()

    current_selected_item = PRODUCT_CATALOG[st.session_state.selected_item_id]
    st.success(f"**Selected Product:** {current_selected_item['name']} (ID: {st.session_state.selected_item_id})")
    st.divider()

    # --- Input Form ---
    st.subheader("2. Enter Forecast Parameters")
    with st.form(key="prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("#### 📅 Core Details")
            date = st.date_input("Date", datetime.date.today())
            store = st.text_input("Store ID", "S001")
            
        with col2:
            st.markdown("#### 📈 Market Conditions")
            price = st.number_input("Price ($)", min_value=0.0, value=current_selected_item['price'], step=0.01)
            discount = st.number_input("Discount (%)", min_value=0, max_value=100, value=10)
            competitor_price = st.number_input("Competitor Price ($)", min_value=0.0, value=round(current_selected_item['price'] * 0.98, 2), step=0.01)

        with col3:
            st.markdown("#### 🌍 External Factors")
            demand_forecast = st.number_input("Existing Forecast (Baseline)", min_value=0.0, value=150.0)
            holiday_promotion = st.selectbox("Holiday/Promotion", [0, 1], format_func=lambda x: "Yes (Promotion)" if x == 1 else "No (Standard Day)")
            weather = st.selectbox("Weather Condition", ["Sunny", "Rainy", "Cloudy", "Snowy"])

        category = current_selected_item['category']
        region = st.selectbox("Region", ["North", "South", "East", "West"], key="region_select")
        season = st.selectbox("Seasonality", ["Autumn", "Winter", "Spring", "Summer"], key="season_select")
        
        submit_button = st.form_submit_button(label="Generate AI Forecast 🚀")
    st.divider()

    # --- Prediction Logic & Output ---
    st.subheader("3. Your AI Forecast & Analysis")
    prediction_placeholder = st.empty()

    if submit_button:
        if model is None or explainer is None:
            st.error("Model/Explainer not loaded. Cannot make prediction.")
        else:
            input_data = {
                "Date": date, "store": store, "item": st.session_state.selected_item_id,
                "Category": category, "Region": region, "Price": price, "Discount": discount,
                "Competitor Pricing": competitor_price, "Demand Forecast": demand_forecast,
                "Weather Condition": weather, "Seasonality": season,
                "Holiday/Promotion": holiday_promotion
            }

            with st.spinner("🧠 AI Analyzing... Please wait..."):
                final_df = create_features_for_prediction(input_data)
                
                if final_df is not None:
                    try:
                        prediction_log = model.predict(final_df)
                        prediction = np.expm1(prediction_log)[0]
                        
                        with st.spinner("Calculating prediction drivers..."):
                            shap_values = explainer(final_df)
                        
                        history_entry = {
                            "Timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "Product": current_selected_item['name'],
                            "Date": date.strftime("%Y-%m-%d"),
                            "Store": store,
                            "Forecast": f"{prediction:.0f} units"
                        }
                        st.session_state.forecast_history.insert(0, history_entry)
                        st.session_state.forecast_history = st.session_state.forecast_history[:5]

                        with prediction_placeholder.container():
                            col1, col2 = st.columns([1, 1])
                            with col1:
                                st.metric(
                                    label=f"Forecast for {current_selected_item['name']}",
                                    value=f"{prediction:.0f} units",
                                    delta=f"{prediction - demand_forecast:+.0f} vs. Baseline",
                                )
                                if prediction > demand_forecast * 1.2:
                                    st.warning("High demand predicted.")
                                elif prediction < demand_forecast * 0.8:
                                    st.info("Low demand predicted.")
                                else:
                                    st.success("Demand in line with baseline.")
                            
                            with col2:
                                gauge_max = max(200, demand_forecast * 1.5, prediction * 1.2)
                                fig_gauge = go.Figure(go.Indicator(
                                    mode = "gauge+number", value = prediction,
                                    title = {'text': "Predicted Sales (Units)", 'font': {'color': '#e0e0e0'}},
                                    domain = {'x': [0, 1], 'y': [0, 1]},
                                    gauge = {
                                        'axis': {'range': [0, gauge_max], 'tickfont': {'color': '#e0e0e0'}},
                                        'steps' : [{'range': [0, gauge_max*0.5], 'color': "#1a224a"}, {'range': [gauge_max*0.5, gauge_max*0.8], 'color': "#0d1121"}],
                                        'bar': {'color': "#3D52FF"},
                                        'threshold' : {'line': {'color': "red", 'width': 4}, 'thickness': 0.75, 'value': demand_forecast}
                                    }
                                ))
                                fig_gauge.update_layout(height=250, margin=dict(t=60, b=50), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
                                st.plotly_chart(fig_gauge, use_container_width=True)

                            st.divider()
                            
                            st.subheader("Key Prediction Drivers")
                            st.markdown("Understand the factors influencing this forecast.")
                            shap_fig = create_shap_plot(shap_values, top_n=5)
                            st.plotly_chart(shap_fig, use_container_width=True)
                                
                    except Exception as e:
                        st.error(f"🛑 Error during prediction: {e}")
    else:
         prediction_placeholder.info("Fill in the parameters and click 'Generate AI Forecast' to see the prediction and analysis.")

    st.divider()
    st.subheader("📜 Recent Forecasts")
    if st.session_state.forecast_history:
        history_df = pd.DataFrame(st.session_state.forecast_history)
        st.dataframe(history_df, use_container_width=True, hide_index=True)
    else:
        st.text("No forecasts made yet in this session.")
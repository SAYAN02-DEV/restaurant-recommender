import streamlit as st
import pandas as pd
import requests

st.set_page_config(page_title="Zomato RecSys", layout="wide")
st.title("🍔 Restaurant Recommendation Engine")

# Base API URL
API_URL = "http://localhost:8000"

@st.cache_data
def load_data():
    interactions = pd.read_csv("train_interactions.csv")
    rests = pd.read_csv("restaurants.csv")
    return interactions, rests

interactions_df, rests_df = load_data()

# --- SECTION 1: User Recommendations ---
st.header("👤 User Recommendations")
user_list = sorted(interactions_df['user_id'].unique().tolist())

# Add a completely new user for cold-start demo
user_list.insert(0, 999999) 

col1, col2 = st.columns([1, 2])

with col1:
    selected_user = st.selectbox("Select User ID", user_list)
    
    st.subheader("User History")
    if selected_user == 999999:
        st.info("New User - No History")
    else:
        history = interactions_df[interactions_df['user_id'] == selected_user].tail(5)
        history_detailed = history.merge(rests_df, on='restaurant_id')[['name', 'cuisines', 'rating']]
        st.dataframe(history_detailed, hide_index=True)

with col2:
    if st.button("Get Recommendations", type="primary"):
        with st.spinner("Fetching from API..."):
            try:
                res = requests.post(f"{API_URL}/recommend", json={"user_id": int(selected_user)})
                if res.status_code == 200:
                    data = res.json()
                    st.success(f"Reason: **{data['reason']}**")
                    recs_df = pd.DataFrame(data['recommendations'])
                    st.dataframe(recs_df[['name', 'cuisines', 'location', 'cost', 'rating']], hide_index=True, use_container_width=True)
                else:
                    st.error(f"API Error: {res.text}")
            except Exception as e:
                st.error(f"Failed to connect to API: {e}. Make sure uvicorn is running on port 8000.")

st.divider()

# --- SECTION 2: Similar Restaurants ---
st.header("🍽️ Find Similar Restaurants")

rest_options = rests_df['name'] + " (ID: " + rests_df['restaurant_id'].astype(str) + ")"
selected_rest_str = st.selectbox("Select a Restaurant", rest_options)
selected_rest_id = int(selected_rest_str.split("(ID: ")[-1].replace(")", ""))

if st.button("Find Similar"):
    with st.spinner("Fetching similar items..."):
        try:
            res = requests.get(f"{API_URL}/similar/{selected_rest_id}")
            if res.status_code == 200:
                data = res.json()
                st.write(f"Top 10 similar to **{selected_rest_str.split(' (ID')[0]}**")
                sim_df = pd.DataFrame(data['recommendations'])
                st.dataframe(sim_df[['name', 'cuisines', 'location', 'cost', 'rating']], hide_index=True, use_container_width=True)
            else:
                st.error(f"API Error: {res.text}")
        except Exception as e:
            st.error(f"Failed to connect to API: {e}. Make sure uvicorn is running on port 8000.")

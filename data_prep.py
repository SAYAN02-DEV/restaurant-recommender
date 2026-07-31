import pandas as pd
import numpy as np
import random
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

def generate_mock_zomato_data(n_restaurants=2000):
    locations = ['BTM', 'Koramangala 5th Block', 'HSR', 'Indiranagar', 'Jayanagar', 'JP Nagar', 'Whitefield', 'Marathahalli']
    cuisines_list = ['North Indian', 'South Indian', 'Chinese', 'Fast Food', 'Beverages', 'Desserts', 'Biryani', 'Continental', 'Italian', 'Cafe']
    
    data = []
    for i in range(n_restaurants):
        name = f"Restaurant_{i}"
        location = np.random.choice(locations)
        
        # 1 to 3 cuisines
        n_cuisines = np.random.randint(1, 4)
        cuisines = ", ".join(np.random.choice(cuisines_list, n_cuisines, replace=False))
        
        # Rating out of 5, skewed towards 3.5 - 4.5
        rate = np.random.normal(3.8, 0.5)
        rate = max(1.0, min(5.0, rate))
        rate_str = f"{rate:.1f}/5" if np.random.rand() > 0.1 else "NEW"
        
        votes = int(np.random.exponential(500))
        
        cost = int(np.random.normal(600, 200))
        cost = max(100, cost)
        cost_str = f"{cost:,}"
        
        data.append({
            'name': name,
            'location': location,
            'cuisines': cuisines,
            'rate': rate_str,
            'votes': votes,
            'approx_cost(for two people)': cost_str
        })
        
    df = pd.DataFrame(data)
    df.index.name = 'restaurant_id'
    df.reset_index(inplace=True)
    return df

def clean_zomato_data(df):
    # Handle rating
    def parse_rate(r):
        if pd.isna(r) or r == 'NEW' or r == '-':
            return np.nan
        try:
            return float(r.split('/')[0])
        except:
            return np.nan
            
    df['rating'] = df['rate'].apply(parse_rate)
    df['rating'].fillna(df['rating'].mean(), inplace=True)
    
    # Handle cost
    def parse_cost(c):
        if pd.isna(c):
            return np.nan
        try:
            return float(str(c).replace(',', ''))
        except:
            return np.nan
            
    df['cost'] = df['approx_cost(for two people)'].apply(parse_cost)
    df['cost'].fillna(df['cost'].median(), inplace=True)
    
    # Clean cuisines and location
    df['cuisines'] = df['cuisines'].fillna('Unknown')
    df['location'] = df['location'].fillna('Unknown')
    
    return df

def generate_user_interactions(restaurants_df, n_users=2000, n_interactions=30000):
    restaurant_ids = restaurants_df['restaurant_id'].values
    
    # Power-law user activity
    user_activity = np.random.zipf(1.5, n_users)
    user_activity = user_activity / user_activity.sum()
    
    # Assign interactions to users based on power-law
    users = np.arange(n_users)
    chosen_users = np.random.choice(users, size=n_interactions, p=user_activity)
    
    # Popularity bias for restaurants
    rest_popularity = np.random.zipf(1.2, len(restaurant_ids))
    rest_popularity = rest_popularity / rest_popularity.sum()
    
    # Cuisine affinity: pre-assign 1-2 favorite cuisines per user
    all_cuisines = set()
    for c_str in restaurants_df['cuisines']:
        for c in c_str.split(','):
            all_cuisines.add(c.strip())
    all_cuisines = list(all_cuisines)
    
    user_fav_cuisines = {u: np.random.choice(all_cuisines, np.random.randint(1, 3), replace=False) for u in users}
    
    # Map restaurants to their cuisines for fast lookup
    rest_to_cuisines = {row['restaurant_id']: [c.strip() for c in row['cuisines'].split(',')] for _, row in restaurants_df.iterrows()}
    
    interactions = []
    
    # Base timestamp
    start_time = pd.Timestamp('2023-01-01')
    
    for u in chosen_users:
        # 70% chance to pick from favorite cuisine, 30% from general popularity
        if np.random.rand() < 0.7:
            favs = user_fav_cuisines[u]
            valid_rests = [r for r, c_list in rest_to_cuisines.items() if any(f in c_list for f in favs)]
            if valid_rests:
                r = np.random.choice(valid_rests)
            else:
                r = np.random.choice(restaurant_ids, p=rest_popularity)
        else:
            r = np.random.choice(restaurant_ids, p=rest_popularity)
            
        timestamp = start_time + pd.Timedelta(minutes=np.random.randint(0, 500000))
        
        # Rating logic: usually good, sometimes bad
        rating = np.random.choice([1, 2, 3, 4, 5], p=[0.05, 0.05, 0.1, 0.4, 0.4])
        
        interactions.append({
            'user_id': u,
            'restaurant_id': r,
            'timestamp': timestamp,
            'rating': rating
        })
        
    interactions_df = pd.DataFrame(interactions)
    interactions_df.sort_values('timestamp', inplace=True)
    return interactions_df

def plot_eda(restaurants_df, interactions_df):
    os.makedirs('eda_plots', exist_ok=True)
    
    # 1. Cuisine distribution
    all_c = []
    for c in restaurants_df['cuisines']:
        all_c.extend([x.strip() for x in c.split(',')])
    c_counts = pd.Series(all_c).value_counts().head(15)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x=c_counts.values, y=c_counts.index)
    plt.title('Top 15 Cuisines in Bangalore')
    plt.tight_layout()
    plt.savefig('eda_plots/cuisine_dist.png')
    plt.close()
    
    # 2. Cost distribution
    plt.figure(figsize=(10, 6))
    sns.histplot(restaurants_df['cost'], bins=30, kde=True)
    plt.title('Cost for Two People Distribution')
    plt.tight_layout()
    plt.savefig('eda_plots/cost_dist.png')
    plt.close()
    
    # 3. User activity distribution (power-law)
    user_counts = interactions_df['user_id'].value_counts()
    plt.figure(figsize=(10, 6))
    plt.plot(user_counts.values)
    plt.title('User Activity Distribution (Long Tail)')
    plt.xlabel('Users sorted by activity')
    plt.ylabel('Number of interactions')
    plt.tight_layout()
    plt.savefig('eda_plots/user_activity.png')
    plt.close()
    
    # 4. Restaurant popularity
    rest_counts = interactions_df['restaurant_id'].value_counts()
    plt.figure(figsize=(10, 6))
    plt.plot(rest_counts.values)
    plt.title('Restaurant Popularity Distribution (Long Tail)')
    plt.xlabel('Restaurants sorted by popularity')
    plt.ylabel('Number of interactions')
    plt.tight_layout()
    plt.savefig('eda_plots/restaurant_popularity.png')
    plt.close()
    
    print("EDA plots saved in 'eda_plots' directory.")
    print("\nDataset Stats:")
    print(f"Total Restaurants: {len(restaurants_df)}")
    print(f"Total Users: {interactions_df['user_id'].nunique()}")
    print(f"Total Interactions: {len(interactions_df)}")

if __name__ == "__main__":
    print("Generating mock Zomato dataset (since real one is ~500MB and requires Kaggle Auth)...")
    raw_df = generate_mock_zomato_data(n_restaurants=2000)
    
    print("Cleaning restaurant data...")
    clean_df = clean_zomato_data(raw_df)
    clean_df.to_csv('restaurants.csv', index=False)
    
    print("Generating synthetic user interactions (~30k) with realistic biases...")
    interactions_df = generate_user_interactions(clean_df, n_users=2000, n_interactions=30000)
    interactions_df.to_csv('interactions.csv', index=False)
    
    print("Running EDA...")
    plot_eda(clean_df, interactions_df)
    print("Stage 1 Data Prep and EDA complete.")

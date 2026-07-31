import pandas as pd
import numpy as np
import pickle

class HybridRecommender:
    def __init__(self, rests_df, train_interactions, min_interactions=5):
        self.rests_df = rests_df
        self.train_interactions = train_interactions
        self.min_interactions = min_interactions
        
        # Load CF Model
        with open('cf_model.pkl', 'rb') as f:
            cf_data = pickle.load(f)
            self.cf_model = cf_data['model']
            self.train_user_item = cf_data['train_user_item']
            
        # Load Content Model
        with open('content_model.pkl', 'rb') as f:
            content_data = pickle.load(f)
            self.content_sim = content_data['cosine_sim']
            
        # Precompute Popularity
        self.popularity = self.train_interactions['restaurant_id'].value_counts().to_dict()
        self.rests_df['pop_score'] = self.rests_df['restaurant_id'].map(self.popularity).fillna(0)
        
        # User Interaction Counts
        self.user_counts = self.train_interactions['user_id'].value_counts().to_dict()

    def get_user_history(self, user_id):
        return self.train_interactions[self.train_interactions['user_id'] == user_id]['restaurant_id'].tolist()

    def recommend(self, user_id, top_n=10, location_filter=None):
        user_interacted_count = self.user_counts.get(user_id, 0)
        reason = ""
        
        if user_interacted_count >= self.min_interactions:
            # Warm User: Use CF
            reason = "based on your order history (Collaborative Filtering)"
            ids, scores = self.cf_model.recommend(user_id, self.train_user_item[user_id], N=top_n*2, filter_already_liked_items=True)
            recs = self.rests_df[self.rests_df['restaurant_id'].isin(ids)].copy()
            # Sort by CF score logic since dataframe filter loses order
            recs['cf_score'] = recs['restaurant_id'].map(dict(zip(ids, scores)))
            recs = recs.sort_values('cf_score', ascending=False)
            
        elif user_interacted_count > 0:
            # Cold-ish User: Content-based on past few interactions
            reason = "similar to your recent orders (Content-Based)"
            history = self.get_user_history(user_id)
            
            # Aggregate similarities across all items in history
            sim_scores = np.zeros(len(self.rests_df))
            for item_id in history:
                sim_scores += self.content_sim[item_id]
            
            sim_scores = sim_scores / len(history)
            
            # Zero out already interacted
            for item_id in history:
                sim_scores[item_id] = -1
                
            top_indices = sim_scores.argsort()[::-1][:top_n*2]
            recs = self.rests_df.iloc[top_indices].copy()
            
        else:
            # Completely New User: Popularity baseline
            reason = "popular restaurants (Trending)"
            recs = self.rests_df.sort_values('pop_score', ascending=False)
            
        # Apply optional location filter (e.g. for fallback/cold start diversity)
        if location_filter:
            recs = recs[recs['location'] == location_filter]
            reason += f" near {location_filter}"
            
        # Return top N
        recs = recs.head(top_n)
        return recs, reason

if __name__ == "__main__":
    print("Loading data for Hybrid Recommender...")
    rests_df = pd.read_csv('restaurants.csv')
    train_interactions = pd.read_csv('train_interactions.csv')
    
    recommender = HybridRecommender(rests_df, train_interactions)
    
    print("\n--- Testing Hybrid Recommender ---")
    
    # 1. Warm User
    warm_user = train_interactions['user_id'].value_counts().index[0]
    print(f"\n[Test 1] Warm User ({warm_user}) - Interactions: {recommender.user_counts.get(warm_user)}")
    recs, reason = recommender.recommend(warm_user, top_n=5)
    print(f"Reason: {reason}")
    for _, r in recs.iterrows():
        print(f" - {r['name']} | {r['cuisines']} | {r['location']}")
        
    # 2. Cold-ish User
    cold_user_candidates = [u for u, c in recommender.user_counts.items() if c > 0 and c < 5]
    if cold_user_candidates:
        cold_user = cold_user_candidates[0]
        print(f"\n[Test 2] Cold User ({cold_user}) - Interactions: {recommender.user_counts.get(cold_user)}")
        recs, reason = recommender.recommend(cold_user, top_n=5)
        print(f"Reason: {reason}")
        for _, r in recs.iterrows():
            print(f" - {r['name']} | {r['cuisines']} | {r['location']}")
            
    # 3. New User (No Interactions)
    new_user = 999999 
    print(f"\n[Test 3] Completely New User ({new_user}) - Interactions: 0")
    recs, reason = recommender.recommend(new_user, top_n=5, location_filter="BTM")
    print(f"Reason: {reason}")
    for _, r in recs.iterrows():
        print(f" - {r['name']} | Pop Score: {r['pop_score']} | {r['location']}")
        
    print("\nStage 4 Hybrid logic complete.")

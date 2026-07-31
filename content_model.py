import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.metrics.pairwise import cosine_similarity
import pickle

def build_content_features(restaurants_df):
    # 1. TF-IDF on Cuisines
    tfidf = TfidfVectorizer(stop_words='english')
    cuisine_matrix = tfidf.fit_transform(restaurants_df['cuisines'])
    cuisine_df = pd.DataFrame(cuisine_matrix.toarray(), columns=[f"cuisine_{c}" for c in tfidf.get_feature_names_out()])
    
    # 2. One-hot on Location
    encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    loc_matrix = encoder.fit_transform(restaurants_df[['location']])
    loc_df = pd.DataFrame(loc_matrix, columns=[f"loc_{c}" for c in encoder.get_feature_names_out()])
    
    # 3. Min-Max scale Cost and Rating
    scaler = MinMaxScaler()
    num_matrix = scaler.fit_transform(restaurants_df[['cost', 'rating']])
    num_df = pd.DataFrame(num_matrix, columns=['norm_cost', 'norm_rating'])
    
    # 4. Combine all features
    feature_matrix = pd.concat([cuisine_df, loc_df, num_df], axis=1)
    
    return feature_matrix, tfidf, encoder, scaler

def get_similar_restaurants(restaurant_idx, sim_matrix, df, top_n=5):
    sim_scores = list(enumerate(sim_matrix[restaurant_idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:top_n+1]
    
    rest_indices = [i[0] for i in sim_scores]
    return df.iloc[rest_indices]

if __name__ == "__main__":
    print("Loading restaurant data...")
    df = pd.read_csv('restaurants.csv')
    df['cost'] = df['cost'].fillna(df['cost'].median())
    df['rating'] = df['rating'].fillna(df['rating'].median())
    df['cuisines'] = df['cuisines'].fillna('Unknown')
    df['location'] = df['location'].fillna('Unknown')
    
    print("Building content features...")
    feature_matrix, tfidf, encoder, scaler = build_content_features(df)
    
    print("Computing cosine similarity matrix...")
    cosine_sim = cosine_similarity(feature_matrix, feature_matrix)
    
    # Save the necessary artifacts for serving later
    with open('content_model.pkl', 'wb') as f:
        pickle.dump({
            'feature_matrix': feature_matrix,
            'cosine_sim': cosine_sim,
            'tfidf': tfidf,
            'encoder': encoder,
            'scaler': scaler,
            'restaurant_ids': df['restaurant_id'].values
        }, f)
        
    print("Content model artifacts saved to content_model.pkl")
    
    # Sample Output
    sample_idx = 0
    sample_rest = df.iloc[sample_idx]
    
    print(f"\n--- Testing Content-Based Similarity ---")
    print(f"Target Restaurant: {sample_rest['name']} | Cuisines: {sample_rest['cuisines']} | Loc: {sample_rest['location']} | Cost: {sample_rest['cost']} | Rating: {sample_rest['rating']}")
    
    similar_rests = get_similar_restaurants(sample_idx, cosine_sim, df, top_n=5)
    print("\nTop 5 Similar Restaurants:")
    for _, row in similar_rests.iterrows():
        print(f"- {row['name']} | Cuisines: {row['cuisines']} | Loc: {row['location']} | Cost: {row['cost']} | Rating: {row['rating']}")
        
    print("\nStage 2 Content-based model complete.")

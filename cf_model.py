import pandas as pd
import numpy as np
import scipy.sparse as sparse
import pickle
import implicit

def time_based_split(interactions_df):
    interactions_df['timestamp'] = pd.to_datetime(interactions_df['timestamp'])
    interactions_df = interactions_df.sort_values(['user_id', 'timestamp'])
    
    # Hold out the most recent interaction for each user
    test_df = interactions_df.groupby('user_id').tail(1)
    
    # Train set is everything else
    train_df = interactions_df.drop(test_df.index)
    
    return train_df, test_df

def build_interaction_matrix(df, n_users, n_items):
    # Create sparse matrix: rows are users, columns are items
    # Using 'rating' as confidence/weight
    user_item_matrix = sparse.csr_matrix(
        (df['rating'].values, (df['user_id'].values, df['restaurant_id'].values)),
        shape=(n_users, n_items)
    )
    return user_item_matrix

if __name__ == "__main__":
    print("Loading datasets...")
    interactions_df = pd.read_csv('interactions.csv')
    rests_df = pd.read_csv('restaurants.csv')
    
    n_users = interactions_df['user_id'].max() + 1
    n_items = rests_df['restaurant_id'].max() + 1
    
    print("Performing time-based holdout split...")
    train_df, test_df = time_based_split(interactions_df)
    
    # Save the splits for evaluation in Stage 5
    train_df.to_csv('train_interactions.csv', index=False)
    test_df.to_csv('test_interactions.csv', index=False)
    
    print("Building interaction matrix...")
    train_user_item = build_interaction_matrix(train_df, n_users, n_items)
    # Implicit expects item-user matrix for training
    train_item_user = train_user_item.T.tocsr()
    
    print("Training Implicit ALS model...")
    # alpha configures confidence scaling
    alpha = 40
    model = implicit.als.AlternatingLeastSquares(factors=20, regularization=0.1, iterations=50, random_state=42)
    model.fit(train_item_user * alpha)
    
    print("Saving Collaborative Filtering model artifacts...")
    with open('cf_model.pkl', 'wb') as f:
        pickle.dump({
            'model': model,
            'train_user_item': train_user_item,
            'n_users': n_users,
            'n_items': n_items
        }, f)
        
    print("\n--- Testing Collaborative Filtering Model ---")
    # Test on a warm user (user who has some training history)
    sample_user = train_df['user_id'].value_counts().index[0]  # Pick user with most interactions
    user_history = train_df[train_df['user_id'] == sample_user]['restaurant_id'].tolist()
    
    # Recommend top 5
    ids, scores = model.recommend(sample_user, train_user_item[sample_user], N=5, filter_already_liked_items=True)
    
    print(f"Target User: {sample_user} | Training interactions: {len(user_history)}")
    print("Top 5 Recommended Restaurants (CF):")
    for r_id, score in zip(ids, scores):
        rest = rests_df[rests_df['restaurant_id'] == r_id].iloc[0]
        print(f"- {rest['name']} | Cuisines: {rest['cuisines']} | Score: {score:.3f}")
        
    print("\nStage 3 Collaborative filtering model complete.")

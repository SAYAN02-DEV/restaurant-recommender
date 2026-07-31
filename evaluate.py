import pandas as pd
import numpy as np
import math
from hybrid_model import HybridRecommender

def get_metrics(recommended_ids, true_id, k=10):
    rec_k = recommended_ids[:k]
    
    # Hit / Recall
    hit = 1 if true_id in rec_k else 0
    
    # Precision
    precision = hit / k
    
    # NDCG
    ndcg = 0
    if hit:
        rank = rec_k.index(true_id) + 1
        ndcg = 1 / math.log2(rank + 1)
        
    return precision, hit, ndcg

def evaluate_models():
    print("Loading datasets for evaluation...")
    rests_df = pd.read_csv('restaurants.csv')
    train_df = pd.read_csv('train_interactions.csv')
    test_df = pd.read_csv('test_interactions.csv')
    
    # Init Hybrid Recommender
    hybrid = HybridRecommender(rests_df, train_df, min_interactions=5)
    
    # Popularity Baseline logic
    pop_scores = train_df['restaurant_id'].value_counts().to_dict()
    popular_rests = rests_df.copy()
    popular_rests['pop_score'] = popular_rests['restaurant_id'].map(pop_scores).fillna(0)
    top_popular = popular_rests.sort_values('pop_score', ascending=False)['restaurant_id'].tolist()
    
    results = {
        'warm': {'hybrid': {'p': [], 'r': [], 'ndcg': []}, 'baseline': {'p': [], 'r': [], 'ndcg': []}},
        'cold': {'hybrid': {'p': [], 'r': [], 'ndcg': []}, 'baseline': {'p': [], 'r': [], 'ndcg': []}}
    }
    
    # Evaluate over test set
    for _, row in test_df.iterrows():
        u = row['user_id']
        true_item = row['restaurant_id']
        
        # User type
        u_count = hybrid.user_counts.get(u, 0)
        u_type = 'warm' if u_count >= 5 else 'cold'
        
        # Hybrid Recs
        h_recs, _ = hybrid.recommend(u, top_n=10)
        h_ids = h_recs['restaurant_id'].tolist()
        
        # Baseline Recs (exclude train history to be fair, though global top_pop is standard)
        history = hybrid.get_user_history(u)
        b_ids = [i for i in top_popular if i not in history][:10]
        
        # Metrics Hybrid
        hp, hr, hn = get_metrics(h_ids, true_item, k=10)
        results[u_type]['hybrid']['p'].append(hp)
        results[u_type]['hybrid']['r'].append(hr)
        results[u_type]['hybrid']['ndcg'].append(hn)
        
        # Metrics Baseline
        bp, br, bn = get_metrics(b_ids, true_item, k=10)
        results[u_type]['baseline']['p'].append(bp)
        results[u_type]['baseline']['r'].append(br)
        results[u_type]['baseline']['ndcg'].append(bn)
        
    # Aggregate and Format Output
    output = "## Stage 5 Evaluation Results\n\n"
    output += "| User Segment | Model | Precision@10 | Recall@10 | NDCG@10 |\n"
    output += "|---|---|---|---|---|\n"
    
    for segment in ['warm', 'cold']:
        if len(results[segment]['hybrid']['p']) == 0: continue
        
        for model in ['hybrid', 'baseline']:
            p = np.mean(results[segment][model]['p'])
            r = np.mean(results[segment][model]['r'])
            ndcg = np.mean(results[segment][model]['ndcg'])
            
            output += f"| {segment.capitalize()} (n={len(results[segment][model]['p'])}) | {model.capitalize()} | {p:.4f} | {r:.4f} | {ndcg:.4f} |\n"
            
    print(output)
    
    with open('evaluation_results.md', 'w') as f:
        f.write(output)

if __name__ == "__main__":
    evaluate_models()
    print("\nStage 5 Evaluation complete.")

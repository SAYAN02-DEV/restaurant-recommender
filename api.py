from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import pandas as pd
import numpy as np
from hybrid_model import HybridRecommender

app = FastAPI(title="Restaurant Recommendation API")

# Load data and initialize recommender globally
try:
    rests_df = pd.read_csv('restaurants.csv')
    train_df = pd.read_csv('train_interactions.csv')
    recommender = HybridRecommender(rests_df, train_df, min_interactions=5)
except Exception as e:
    print(f"Error loading models: {e}")

# Pydantic Schemas
class RecommendRequest(BaseModel):
    user_id: int
    location: Optional[str] = None

class RestaurantResponse(BaseModel):
    restaurant_id: int
    name: str
    cuisines: str
    location: str
    cost: float
    rating: float

class RecommendResponse(BaseModel):
    user_id: int
    reason: str
    recommendations: List[RestaurantResponse]

class SimilarResponse(BaseModel):
    restaurant_id: int
    recommendations: List[RestaurantResponse]

@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": recommender is not None}

@app.post("/recommend", response_model=RecommendResponse)
def get_recommendations(req: RecommendRequest):
    try:
        recs_df, reason = recommender.recommend(req.user_id, top_n=10, location_filter=req.location)
        
        recs = []
        for _, row in recs_df.iterrows():
            recs.append(RestaurantResponse(
                restaurant_id=row['restaurant_id'],
                name=row['name'],
                cuisines=row['cuisines'],
                location=row['location'],
                cost=row['cost'],
                rating=row['rating']
            ))
            
        return RecommendResponse(
            user_id=req.user_id,
            reason=reason,
            recommendations=recs
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/similar/{restaurant_id}", response_model=SimilarResponse)
def get_similar(restaurant_id: int):
    try:
        if restaurant_id not in recommender.rests_df['restaurant_id'].values:
            raise HTTPException(status_code=404, detail="Restaurant not found")
            
        sim_scores = recommender.content_sim[restaurant_id]
        
        # Get top 11 (including self), then slice out self
        top_indices = sim_scores.argsort()[::-1][1:11]
        recs_df = recommender.rests_df.iloc[top_indices]
        
        recs = []
        for _, row in recs_df.iterrows():
            recs.append(RestaurantResponse(
                restaurant_id=row['restaurant_id'],
                name=row['name'],
                cuisines=row['cuisines'],
                location=row['location'],
                cost=row['cost'],
                rating=row['rating']
            ))
            
        return SimilarResponse(
            restaurant_id=restaurant_id,
            recommendations=recs
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

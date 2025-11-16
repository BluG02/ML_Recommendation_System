import os
import pandas as pd
import numpy as np
import pickle
from typing import List, Dict, Set

# --- 1. Configuration ---
# Paths to the outputs of each model
RESULTS_DIR = "./results" 
ALS_PATH = os.path.join(RESULTS_DIR, "als_top200_per_user.csv")
CBF_PATH = os.path.join(RESULTS_DIR, "top200_per_track_final.csv")
MARKOV_PATH = os.path.join(RESULTS_DIR, "markov_top200_transitions.csv")
TREND_PATH = os.path.join(RESULTS_DIR, "rag_trend_db_track_set.pkl")

# Weights for the 'Weighted Sum' (adjustable)
# --- MODIFICATION: Increase ALS weight to respect baseline rankings more ---
# W_ALS = 0.7        # 1. Personal Preference (CF) - high weight
# W_CONTENT = 0.1    # 2. Content Similarity (CBF)
# W_SEQUENTIAL = 0.15 # 3. Sequential Context (Markov)
# W_TREND = 0.05     # 4. Latest Trend (RAG-sim)


# --- ALS + Context(CBF+Markov)
W_ALS = 0.7        # 1. ALS 70% 
W_CONTENT = 0.1    # 2. CBF 10%
W_SEQUENTIAL = 0.1 # 3. Markov 10%
W_TREND = 0.1      # 4. Trend 10%

# Number of final recommendations
TOP_K_FINAL = 10

class HybridRecommender:
    """
    Dynamic hybrid recommendation system integrating 4 components:
    (1) ALS (2) CBF (3) Markov (4) Trend
    """
    
    def __init__(self):
        print("[Init] Loading all models into memory...")
        # 1. Load ALS recommendation candidates (initial candidate set)
        self.df_als = pd.read_csv(ALS_PATH)
        
        # 2. Load CBF similarity map (Track A -> Track B similarity)
        self.df_cbf = pd.read_csv(CBF_PATH)
        
        # 3. Load Markov transition probability map (Track A -> Track B probability)
        self.df_markov = pd.read_csv(MARKOV_PATH)
        
        # 4. Load Trend DB (November Track Set)
        with open(TREND_PATH, 'rb') as f:
            self.trend_set: Set[str] = pickle.load(f)
            
        print(f"[Init] ALS Users: {self.df_als['user_id'].nunique():,}")
        print(f"[Init] CBF Tracks: {self.df_cbf['track_A'].nunique():,}")
        print(f"[Init] Markov Tracks: {self.df_markov['track_A'].nunique():,}")
        print(f"[Init] Trend DB Tracks: {len(self.trend_set):,}")
        print("[Init] Recommender is ready.\n")

    # --- MODIFICATION: Fix double normalization bug for CBF/Markov ---
    def _normalize_als_score(self, candidates_df: pd.DataFrame):
        """
        Min-Max scales only the ALS score (which is not 0-1).
        CBF, Markov, and Trend are already on a [0, 1] scale and are not touched.
        """
        col = 'score_als'
        min_val = candidates_df[col].min()
        max_val = candidates_df[col].max()
        if max_val - min_val > 0:
            candidates_df[col] = (candidates_df[col] - min_val) / (max_val - min_val)
        else:
            # If all values are zero or a single value, set to 0.0
            candidates_df[col] = 0.0
        return candidates_df
    # --- END MODIFICATION ---

    def recommend(self, user_id: str, last_track_id: str, top_k: int = TOP_K_FINAL) -> pd.DataFrame:
        """
        Generates a recommendation list 'for this moment'.
        
        Args:
            user_id (str): The user ID to receive recommendations
            last_track_id (str): The track ID the user 'just listened to'
            top_k (int): The final number of recommendations to return
            
        Returns:
            pd.DataFrame: The final Top-K recommendation list
        """
        
        # --- 1. Generate Candidates (Retrieve) ---
        candidates = self.df_als[self.df_als['user_id'] == user_id]
        if candidates.empty:
            print(f"[Warning] New user ({user_id}) or no ALS candidates. Returning empty.")
            return pd.DataFrame()
            
        candidates = candidates[['track_id', 'score']].copy()
        candidates.rename(columns={'score': 'score_als'}, inplace=True)

        # --- 2. Calculate Scores (Augment) ---
        
        # (1) Content Similarity (CBF) Score
        cbf_scores = self.df_cbf[self.df_cbf['track_A'] == last_track_id]
        candidates = pd.merge(
            candidates,
            cbf_scores[['track_B', 'similarity']],
            left_on='track_id',
            right_on='track_B',
            how='left'
        ).rename(columns={'similarity': 'score_cbf'})

        # (2) Sequential Context (Markov) Score
        markov_scores = self.df_markov[self.df_markov['track_A'] == last_track_id]
        candidates = pd.merge(
            candidates,
            markov_scores[['track_B', 'probability']],
            left_on='track_id',
            right_on='track_B',
            how='left'
        ).rename(columns={'probability': 'score_markov'})
        
        # (3) Latest Trend (RAG-sim) Score
        candidates['score_trend'] = candidates['track_id'].apply(
            lambda x: 1.0 if x in self.trend_set else 0.0
        )
        
        # Fill missing (NaN) scores with 0
        candidates.fillna(0, inplace=True)

        # --- 3. Re-ranking ---
        # --- MODIFICATION: Changed function name to reflect normalizing only ALS score ---
        candidates = self._normalize_als_score(candidates)
        # --- END MODIFICATION ---
        
        # Calculate the 'Weighted Sum'
        candidates['final_score'] = (
            W_ALS * candidates['score_als'] +
            W_CONTENT * candidates['score_cbf'] +
            W_SEQUENTIAL * candidates['score_markov'] +
            W_TREND * candidates['score_trend']
        )
        
        # --- 4. Return Final Results ---
        final_recommendations = candidates.sort_values(
            by='final_score', 
            ascending=False
        ).head(top_k)
        
        return final_recommendations

# --- 5. Usage Example (main) ---
if __name__ == "__main__":
    try:
        recommender = HybridRecommender()

        sample_user_id = recommender.df_als['user_id'].iloc[0]
        sample_last_track_id = recommender.df_cbf['track_A'].iloc[0]

        print(f"\n--- 🚀 Recommendation Test ---")
        print(f"User: {sample_user_id}")
        print(f"Last Heard Track: {sample_last_track_id}")
        print("----------------------")

        final_list = recommender.recommend(sample_user_id, sample_last_track_id)
        
        print("\n[Final Top 10 Recommendations]")
        print(final_list.to_string(index=False))

    except FileNotFoundError as e:
        print(f"\n[ERROR] Required files are missing: {e}")
        print(">> Check if all Phase 2 scripts (CBF, ALS, Markov, Trend) have been executed.")
    except Exception as e:
        print(f"\n[An unexpected error occurred]: {e}")
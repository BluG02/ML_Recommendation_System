import pandas as pd
from tqdm import tqdm
from Modeling_hybrid_filtering import HybridRecommender # Import the class we just made

# --- Configuration ---
# 'December test set' generated in Phase 1
TEST_DATA_PATH = "./ml_datasets/test_logs_2014_12_sample.csv"
# Timestamp column from Phase 1
TS_COL = "created_at"
TOP_K = 10 # Set identical to the model's Top-K

def evaluate():
    print("[LOAD] Loading Test Data (December ground truth)...")
    try:
        df_test = pd.read_csv(TEST_DATA_PATH)
    except FileNotFoundError:
        print(f"[ERROR] Test file not found: {TEST_DATA_PATH}")
        return

    # 1. Load the hybrid recommender model (including all DBs)
    try:
        recommender = HybridRecommender()
    except FileNotFoundError:
        print("[ERROR] Model loading failed. Check if all Phase 2 files are in the results/ folder.")
        return

    # 2. Sort by user and time
    df_test[TS_COL] = pd.to_datetime(df_test[TS_COL])
    df_test = df_test.sort_values(by=['user_id', TS_COL], ascending=True)

    # 3. Create 'problem' (Track A) and 'answer' (Track B) sessions
    df_test['last_track_id'] = df_test.groupby('user_id')['track_id'].shift(1)
    df_test = df_test.dropna(subset=['last_track_id'])
    
    # List of 'attempts' to evaluate
    test_sessions = df_test[['user_id', 'last_track_id', 'track_id']]
    # Rename track_id -> ground_truth (answer)
    test_sessions.rename(columns={'track_id': 'ground_truth_track'}, inplace=True)

    print(f"\n[EVAL] Starting evaluation with {len(test_sessions)} 'next track prediction' sessions...")

    total_sessions = 0
    total_hits = 0

    # 4. Start scoring
    for _, row in tqdm(test_sessions.iterrows(), total=len(test_sessions)):
        user_id = row['user_id']
        last_track = row['last_track_id']
        ground_truth = row['ground_truth_track']

        # 5. Submit 'problem' to the model
        try:
            recommendations_df = recommender.recommend(user_id, last_track, top_k=TOP_K)
            
            if recommendations_df.empty:
                continue # Model couldn't provide recommendations for this user/track

            # 6. Create a list of the model's predictions
            predicted_tracks = set(recommendations_df['track_id'])

            # 7. Score
            if ground_truth in predicted_tracks:
                total_hits += 1
            
            total_sessions += 1

        except Exception as e:
            # print(f"Error during recommendation for user {user_id}: {e}")
            pass # Skip if an error occurs during recommendation

    # 8. Calculate final score
    if total_sessions == 0:
        print("\n[EVAL] No sessions available for evaluation.")
        return
        
    hit_rate = (total_hits / total_sessions) * 100
    
    print("\n--- 🏁 Final Evaluation Results ---")
    print(f"   Total Valid Sessions: {total_sessions:,}")
    print(f"   Total Hits @ {TOP_K}: {total_hits:,}")
    print(f"   Hit Rate @ {TOP_K}: {hit_rate:.2f}%")
    print("------------------------")

if __name__ == "__main__":
    evaluate()
import os
import numpy as np
import pandas as pd

# --- Configuration ---
# Output from Phase 2-5 (K-Means)
CLUSTER_MAP_PATH = "./results/kmeans_user_clusters.csv"
# Training data from Phase 1 (original track features)
FEATURES_PATH = "./ml_datasets/train_2014_1~10 after_preprocessing.csv"
# Interaction data from Phase 1 (user-track play counts)
INTERACTIONS_PATH = "./ml_datasets/user_track_interactions.csv"

# 9 audio features used in the CBF proposal
FEATURE_COLS = [
    "danceability", "energy", "valence", "acousticness", "instrumentalness",
    "tempo", "loudness", "liveness", "speechiness"
]
# ---------------------

def main():
    print("[LOAD] Loading K-Means results and source data...")
    try:
        # 1. User -> Cluster mapping
        df_clusters = pd.read_csv(CLUSTER_MAP_PATH)
        # 2. User -> Track mapping (with play counts)
        df_interactions = pd.read_csv(INTERACTIONS_PATH)
        # 3. Track -> Feature mapping
        df_features = pd.read_csv(FEATURES_PATH)
    except FileNotFoundError as e:
        print(f"[ERROR] Input file not found: {e}")
        print(">> Check if Phase 1, 2-2(ALS), and 2-5(KMeans) scripts have all been executed.")
        return

    # 4. Merge all three files
    print("[STEP 1] Merging all data sources...")
    
    # (User + Cluster) + (User + Track + PlayCount)
    df_merged = pd.merge(df_clusters, df_interactions, on='user_id')
    
    # (Above result) + (Track + Features)
    # Select only the required columns from the features file
    feature_cols_with_id = ['track_id'] + FEATURE_COLS
    df_merged = pd.merge(
        df_merged, 
        df_features[feature_cols_with_id], 
        on='track_id'
    )
    
    print(f"[INFO] Merged data shape: {df_merged.shape}")

    # 5. [CORE] Analyze cluster music features (Weighted Average)
    # Instead of a simple average, use 'play_count' for a weighted average.
    # -> Analyzes the features of music "frequently listened to" by that group.
    print("[STEP 2] Analyzing cluster profiles (Weighted Average)...")
    
    def weighted_average(group):
        weights = group['play_count']
        features = group[FEATURE_COLS]
        # Sum of (feature * weight) / Sum of (weights)
        weighted_features = (features.T * weights).T.sum()
        total_weight = weights.sum()
        return weighted_features / total_weight

    # Calculate weighted average for each cluster
    cluster_profiles = df_merged.groupby('cluster').apply(weighted_average)
    
    # Also calculate stats like user count, total plays per cluster
    cluster_stats = df_clusters['cluster'].value_counts().sort_index().to_frame(name='user_count')
    cluster_stats['total_plays'] = df_merged.groupby('cluster')['play_count'].sum()
    
    # Combine stats + profiles
    final_analysis = pd.concat([cluster_stats, cluster_profiles], axis=1)

    print("\n--- 🏁 K-Means Cluster Analysis Results ---")
    # Display up to 3 decimal places
    pd.set_option('display.float_format', '{:.3f}'.format)
    print(final_analysis)
    print("------------------------------------------")
    
    # 6. Save results to CSV (Optional)
    os.makedirs("./results", exist_ok=True)
    out_path = "./results/kmeans_cluster_analysis.csv"
    final_analysis.to_csv(out_path)
    print(f"\n[SAVE] Analysis saved to {out_path}")

if __name__ == "__main__":
    main()
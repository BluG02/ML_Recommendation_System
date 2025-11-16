import os
import pandas as pd
import pickle # Use pickle to save the set object

# --- Configuration ---
# 'November data' (Knowledge DB) generated in Phase 1
DATA_PATH = "ml_datasets/db_latest_2014_11 after_preprocessing.csv" 
# You can also use the version with duplicate track_ids removed from the Phase 1 code.
# DATA_PATH = "./ml_datasets/db_latest_2014_11 after_preprocessing.csv"

# Output file
OUT_DIR = "./results"
# pickle file to save the set object
OUT_FILE = "rag_trend_db_track_set.pkl" 
# ---------------------

def main():
    print(f"[LOAD] Reading Knowledge DB (November Trend) from {DATA_PATH}...")
    try:
        df = pd.read_csv(DATA_PATH)
    except FileNotFoundError:
        print(f"[ERROR] Input file not found: {DATA_PATH}")
        print(">> Phase 1 (Data Preparation) script must be run first.")
        return
    except Exception as e:
        print(f"[ERROR] Loading failed: {e}")
        return

    if 'track_id' not in df.columns:
        print(f"[ERROR] 'track_id' column not found in {DATA_PATH}")
        return

    # 1. Extract all 'track_id's that appeared in the November data
    print("[STEP 1] Extracting unique track_ids from November data...")
    # Remove duplicates using .unique()
    trend_tracks = df['track_id'].unique()
    
    # 2. Convert to a 'set' data structure for fast lookups
    # For "O(1)" lookup (in) speed during RAG's 'Retrieve' step
    trend_track_set = set(trend_tracks)
    
    print(f"[INFO] Number of unique tracks in the November Trend DB: {len(trend_track_set):,}")

    # 3. Save the set object as a pickle file
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, OUT_FILE)
    
    with open(out_path, 'wb') as f:
        pickle.dump(trend_track_set, f)
        
    print(f"\n[SUCCESS] Trend DB (Track ID set) saved to {out_path}")
    print(">> This file will be loaded in Phase 3 (Hybrid) to calculate the 'trend score'.")

if __name__ == "__main__":
    main()
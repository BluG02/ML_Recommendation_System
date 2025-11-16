import os
import pandas as pd
from tqdm import tqdm

# --- Configuration ---
# Path to the raw dataset (used in Phase 1)
DATA_PATH = "data/context_content_features.csv" 
# Timestamp column name detected in Phase 1 (based on team's code)
TS_COL = "created_at" 

# Output files
OUT_DIR = "./results"
OUT_FILE = "markov_top200_transitions.csv"

# Save only the Top 200 most probable transitions for each track
TOP_K = 200
# ---------------------

def main():
    print(f"[LOAD] Reading {DATA_PATH}...")
    try:
        # 1. usecols: Read only the 3 required columns ('user_id', 'track_id', 'created_at').
        # 2. on_bad_lines='skip': Ignores bad lines in the raw CSV.
        df = pd.read_csv(
            DATA_PATH,
            usecols=['user_id', 'track_id', TS_COL],
            on_bad_lines='skip'
        )
        
    except FileNotFoundError:
        print(f"[ERROR] Input file not found: {DATA_PATH}")
        print(">> Phase 1 (Data Preparation) script must be run first.")
        return
    except Exception as e:
        print(f"[ERROR] Loading failed: {e}")
        return

    # 1. Select necessary columns and sort by time
    print("[STEP 1] Sorting data by user and time...")
    
    # Already filtered by usecols, but keeping this check for TS_COL validation.
    if TS_COL not in df.columns:
        print(f"[ERROR] Timestamp column '{TS_COL}' not found in {DATA_PATH}")
        return
        
    # (This line is effectively redundant due to usecols, but left to maintain original structure)
    # df = df[['user_id', 'track_id', TS_COL]].copy() 
    
    df[TS_COL] = pd.to_datetime(df[TS_COL], errors='coerce')
    
    # Remove rows where time conversion failed (NaT)
    df = df.dropna(subset=[TS_COL]) 
    
    df = df.sort_values(by=['user_id', TS_COL], ascending=True)

    # 2. Create (A, B) pairs (using pandas' shift function)
    # Within each user_id group, shift by one to find the 'next track'.
    print("[STEP 2] Creating (Track A, Track B) pairs...")
    df['track_A'] = df['track_id']
    df['track_B'] = df.groupby('user_id')['track_id'].shift(-1)

    # Remove the last track for each user (which has no next track, NaN)
    df = df.dropna(subset=['track_B'])

    # 3. Count (A -> B) transition frequencies
    print("[STEP 3] Counting A -> B transitions...")
    transitions = df.groupby(['track_A', 'track_B']).size().reset_index(name='count_A_to_B')

    # 4. Count total occurrences of 'A'
    print("[STEP 4] Counting total 'A' occurrences...")
    origin_counts = df.groupby('track_A').size().reset_index(name='count_A_total')

    # 5. Calculate P(B|A) probabilities
    print("[STEP 5] Calculating P(B|A) probabilities...")
    matrix = pd.merge(transitions, origin_counts, on='track_A')
    matrix['probability'] = matrix['count_A_to_B'] / matrix['count_A_total']
    
    # 6. Filter Top-K and save
    # For each 'track_A', keep only the Top-K most probable 'track_B's.
    print(f"[STEP 6] Filtering Top-{TOP_K} and saving...")
    matrix = matrix.sort_values(by=['track_A', 'probability'], ascending=[True, False])
    top_k_matrix = matrix.groupby('track_A').head(TOP_K).reset_index(drop=True)

    # 7. Save to CSV file
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, OUT_FILE)
    top_k_matrix.to_csv(out_path, index=False)
    
    print(f"\n[SUCCESS] Markov transition matrix saved to {out_path}")
    print(f"   Total transitions calculated: {len(matrix):,}")
    print(f"   Saved Top-K transitions: {len(top_k_matrix):,}")

    print("\n[PREVIEW]")
    print(top_k_matrix.head(15).to_string(index=False))

if __name__ == "__main__":
    main()
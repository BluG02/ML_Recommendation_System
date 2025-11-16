import os
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from implicit.als import AlternatingLeastSquares
from tqdm import tqdm

# ---------------- Configuration ----------------
# This is a file path, logic must not be changed.
DATA_PATH = "./ml_datasets/user_track_interactions.csv"
OUT_DIR = "./results"
TOP_K = 200
FACTOR_DIM = 64
REGULARIZATION = 0.1
ALPHA = 40
N_ITER = 15
RANDOM_SEED = 42
# ------------------------------------------------


def main():
    print(f"[LOAD] Reading {DATA_PATH} ...")
    df = pd.read_csv(DATA_PATH)
    print(f"[INFO] shape={df.shape}, columns={list(df.columns)}")

    required_cols = {"user_id", "track_id", "play_count"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"CSV must contain {required_cols}")

    # Factorize user and item IDs
    user_codes, user_uniques = pd.factorize(df["user_id"])
    item_codes, item_uniques = pd.factorize(df["track_id"])
    n_users, n_items = len(user_uniques), len(item_uniques)
    print(f"[INFO] unique users={n_users:,}, unique items={n_items:,}")

    # Build sparse matrix for interactions
    data = df["play_count"].astype(float)
    user_item_csr = csr_matrix((data, (user_codes, item_codes)), shape=(n_users, n_items))

    # Apply confidence (ALPHA) as per implicit ALS paper
    user_item_conf = user_item_csr.copy()
    user_item_conf *= ALPHA
    user_item_conf.data += 1.0  # Add 1 for C_ui = 1 + alpha * R_ui
    user_item_conf = user_item_conf.tocsr()
    print(f"[BUILD] CSR matrix shape={user_item_conf.shape}, nnz={user_item_conf.nnz:,}")

    # Initialize ALS model
    model = AlternatingLeastSquares(
        factors=FACTOR_DIM,
        regularization=REGULARIZATION,
        iterations=N_ITER,
        random_state=RANDOM_SEED
    )

    # Train the model
    print("[TRAIN] Fitting ALS model ...")
    model.fit(user_item_conf)
    print("[TRAIN] Done ")

    assert model.user_factors.shape[0] == n_users, "User factor dimension mismatch"
    assert model.item_factors.shape[0] == n_items, "Item factor dimension mismatch"

    print(f"[IO] Ensuring output directory exists: {OUT_DIR}")
    os.makedirs(OUT_DIR, exist_ok=True)

    # Save model components (factors and mappings)
    print(f"[SAVE] Saving model components to {OUT_DIR} ...")
    
    np.save(os.path.join(OUT_DIR, "als_user_factors.npy"), model.user_factors)
    np.save(os.path.join(OUT_DIR, "als_item_factors.npy"), model.item_factors)
    np.save(os.path.join(OUT_DIR, "user_uniques_map.npy"), user_uniques)
    np.save(os.path.join(OUT_DIR, "item_uniques_map.npy"), item_uniques)

    print(f"[SAVE] Components saved: als_user_factors.npy, als_item_factors.npy, user_uniques_map.npy, item_uniques_map.npy")

    # Generate Top-K recommendations
    records = []
    print(f"[INFO] Generating Top-{TOP_K} recommendations for {n_users:,} users...")
    for u in tqdm(range(n_users), desc=f"Top-{TOP_K} per user"):
        user_row = user_item_conf[u]
        # Recommend items
        rec_items, rec_scores = model.recommend(u, user_row, N=TOP_K, filter_already_liked_items=False)
        user_id = user_uniques[u]
        
        for rank, (item_idx, score) in enumerate(zip(rec_items, rec_scores), start=1):
            track_id = item_uniques[item_idx]
            records.append({
                "user_id": user_id,
                "track_id": track_id,
                "rank_in_user": rank,
                "score": float(score)
            })

    # Save recommendations to CSV
    df_topk = pd.DataFrame(records)
    out_path = os.path.join(OUT_DIR, "als_top200_per_user.csv")
    df_topk.to_csv(out_path, index=False)
    print(f"[SAVE] Recommendations saved: {out_path} | rows={len(df_topk):,}")


if __name__ == "__main__":
    main()
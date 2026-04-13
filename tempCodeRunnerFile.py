best_k         = best_params["k"]
best_threshold = best_params["threshold"]
best_partition = next(
    cfg for cfg in PARTITION_CONFIGS if cfg[2] == best_params["partition"]
)
best_resolution = best_params["resolution"]

distances_best, indices_best = compute_knn(X, best_k)

g_best = build_mutual_knn_graph(best_k, best_threshold, distances_best, indices_best)

y_final = run_leiden(
    g_best,
    best_partition[0],
    best_resolution,
    seed         = RANDOM_SEED,
    n_iterations = N_LEIDEN_ITER * 2,  
)

ari_final, nmi_final, nc_final = evaluate(y_true, y_final)
print(f"      Final  ARI={ari_final:.4f}  NMI={nmi_final:.4f}  clusters={nc_final}")

np.save(os.path.join(SAVE_DIR, "labels_pred.npy"), y_final)
print(f"      Saved final predictions → labels_pred.npy")

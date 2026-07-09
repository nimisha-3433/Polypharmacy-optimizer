import argparse
import os
import sys
import warnings
import pickle
import numpy as np
import pandas as pd



def check_deps():
    missing = []
    for pkg, pip_name in [("pandas", "pandas"), ("numpy", "numpy"), ("sklearn", "scikit-learn")]:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pip_name)

    torch_available = True
    try:
        import torch
    except ImportError:
        torch_available = False

    return torch_available




LAB_FEATURES = [
    "creatinine", "lactate", "wbc", "sodium", "potassium",
    "hemoglobin", "platelets", "bicarbonate", "glucose", "bun",
]


DRUG_FEATURES = [
    "vasopressor", "antibiotic", "iv_fluid", "sedative", "diuretic", "insulin",
]


STATE_COLS  = [f"state_{f}"  for f in LAB_FEATURES]   
NEXT_COLS   = [f"next_{f}"   for f in LAB_FEATURES]  
ACTION_COLS = [f"action_{f}" for f in DRUG_FEATURES]  

STATE_DIM  = len(LAB_FEATURES)   # 10
ACTION_DIM = len(DRUG_FEATURES)  # 6


CONTEXT_COLS = ["icustay_id", "subject_id", "hadm_id", "timestep",
                "t_start", "t_end", "icu_death", "first_careunit",
                "gender", "age", "minutes", "done", "reward", "reward_reasons"]



def load_transitions(csv_path):

    df = pd.read_csv(csv_path, low_memory=False)

 
    required = STATE_COLS + NEXT_COLS + ACTION_COLS + ["reward", "done", "icu_death"]

    n_stays   = df["icustay_id"].nunique()
    n_deaths  = df.groupby("icustay_id")["icu_death"].first().sum()
    avg_steps = len(df) / n_stays if n_stays else 0

    print(f"  {len(df):,} transitions,  {n_stays} ICU stays)")
    return df



def run_baseline(df, output_dir):
    from sklearn.ensemble        import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.impute           import SimpleImputer
    from sklearn.pipeline         import Pipeline


    # Features: all 10 lab state values + 6 binary action flags = 16 features
    X = df[STATE_COLS + ACTION_COLS].copy()
    # Target: was this timestep clinically bad? (any negative reward)
    y = (df["reward"] < 0).astype(int)

    print(f"  Input shape : {X.shape}  (10 lab states + 6 drug actions)")
    print(f"  Bad outcomes: {y.sum():,} of {len(y):,} steps ({y.mean():.1%})")

    pipelines = {
        "RandomForest": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("model",  RandomForestClassifier(
                n_estimators=200, max_depth=6, class_weight="balanced",
                random_state=42, n_jobs=-1)),
        ]),
        "GradientBoosting": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("model",  GradientBoostingClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.05,
                subsample=0.8, random_state=42)),
        ]),
    }

    cv      = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores  = {}

    print(f"\n  {'Model':<22} {'AUC-ROC':>10}  {'Avg Precision':>14}  {'Accuracy':>10}")

    for name, pipe in pipelines.items():
        auc = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc").mean()
        ap  = cross_val_score(pipe, X, y, cv=cv, scoring="average_precision").mean()
        acc = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy").mean()
        scores[name] = {"auc": auc, "ap": ap, "acc": acc}
        print(f"  {name:<22} {auc:>10.3f}  {ap:>14.3f}  {acc:>10.3f}")

    # Fit best model on full data and extract feature importances
    best_name = max(scores, key=lambda k: scores[k]["auc"])
    best_pipe = pipelines[best_name]
    best_pipe.fit(X, y)

    fitted_model = best_pipe[-1]
    if hasattr(fitted_model, "feature_importances_"):
        importances = fitted_model.feature_importances_
    elif hasattr(fitted_model, "coef_"):
        importances = np.abs(fitted_model.coef_[0])
    else:
        importances = np.ones(len(STATE_COLS + ACTION_COLS))

    feat_df = pd.DataFrame({
        "feature":    STATE_COLS + ACTION_COLS,
        "importance": importances,
    }).sort_values("importance", ascending=False)

    print(f"\n  Best model : {best_name}  (AUC = {scores[best_name]['auc']:.3f})")
    print("\n  Top-10 Feature Importances:")
    for _, row in feat_df.head(10).iterrows():
        print(f"    {row['feature']:<30} {row['importance']:.4f}")

    # Save artefacts
    model_path = os.path.join(output_dir, "baseline_model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(best_pipe, f)

    feat_df.to_csv(os.path.join(output_dir, "feature_importances.csv"), index=False)
    print(f"\n  Saved → {model_path}")

    return best_pipe



def prepare_tensors(df):
    from sklearn.impute        import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    # Only scale columns that actually have data
    valid_state = [c for c in STATE_COLS if df[c].notna().any()]
    valid_next  = [c.replace("state_", "next_") for c in valid_state]

    n = len(df)

    if not valid_state:
        print(" All zeros!")
        states      = np.zeros((n, STATE_DIM), dtype=np.float32)
        next_states = np.zeros((n, STATE_DIM), dtype=np.float32)
    else:
        imputer = SimpleImputer(strategy="median")
        scaler  = StandardScaler()

        s_scaled  = scaler.fit_transform(imputer.fit_transform(df[valid_state].values))
        ns_scaled = scaler.transform(imputer.transform(df[valid_next].values))

        states      = np.zeros((n, STATE_DIM), dtype=np.float32)
        next_states = np.zeros((n, STATE_DIM), dtype=np.float32)

        # Map back to the correct column positions
        col_positions = [LAB_FEATURES.index(c.replace("state_", "")) for c in valid_state]
        states[:, col_positions]      = s_scaled
        next_states[:, col_positions] = ns_scaled

    print(f"  Lab features with data: {len(valid_state)}/{STATE_DIM}")

    return {
        "states":      states,
        "next_states": next_states,
        "actions":     df[ACTION_COLS].values.astype(np.float32),
        "rewards":     df["reward"].values.astype(np.float32),
        "dones":       df["done"].values.astype(np.float32),
    }


def train_bc(tensors, epochs, output_dir):
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader


    S = torch.tensor(tensors["states"])
    A = torch.tensor(tensors["actions"])
    loader = DataLoader(TensorDataset(S, A), batch_size=64, shuffle=True)

    # Simple 3-layer MLP with layer norm for training stability
    model = nn.Sequential(
        nn.Linear(STATE_DIM, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(0.1),
        nn.Linear(128, 128), nn.ReLU(),
        nn.Linear(128, ACTION_DIM),
    )
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    criterion = nn.BCEWithLogitsLoss()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for states_batch, actions_batch in loader:
            optimiser.zero_grad()
            loss = criterion(model(states_batch), actions_batch)
            loss.backward()
            optimiser.step()
            running_loss += loss.item() * len(states_batch)

        if epoch % max(1, epochs // 5) == 0:
            avg = running_loss / len(tensors["states"])
            print(f"     Epoch {epoch:3d}/{epochs}  BCE loss = {avg:.4f}")

    save_path = os.path.join(output_dir, "bc_model.pt")
    torch.save(model.state_dict(), save_path)
    print(f"     Saved → {save_path}")
    return model


# ── B) Fitted Q-Iteration ─────────────────────────────────────────────────────

def train_fqi(tensors, n_iter, gamma, output_dir):

    from sklearn.ensemble import ExtraTreesRegressor


    S, NS  = tensors["states"], tensors["next_states"]
    A, R, D = tensors["actions"], tensors["rewards"], tensors["dones"]

    # Concatenate state + action as a single feature vector for the tree
    SA      = np.concatenate([S, A], axis=1)
    targets = R.copy()
    n       = len(S)

  
    all_actions = np.array([
        [(idx >> bit) & 1 for bit in range(ACTION_DIM - 1, -1, -1)]
        for idx in range(2 ** ACTION_DIM)
    ], dtype=np.float32)

    forest = None
    for iteration in range(1, n_iter + 1):
        forest = ExtraTreesRegressor(
            n_estimators=100, max_depth=8, n_jobs=-1, random_state=42
        )
        forest.fit(SA, targets)

        best_q_next = np.full(n, -np.inf)
        for action_vec in all_actions:
            SA_next    = np.concatenate([NS, np.tile(action_vec, (n, 1))], axis=1)
            best_q_next = np.maximum(best_q_next, forest.predict(SA_next))

        targets = R + gamma * best_q_next * (1.0 - D)
        td_err  = np.mean((forest.predict(SA) - targets) ** 2)
        print(f"     Iter {iteration}/{n_iter}  TD-error = {td_err:.4f}  "
              f"mean Q = {forest.predict(SA).mean():.3f}")

    save_path = os.path.join(output_dir, "fqi_model.pkl")
    with open(save_path, "wb") as f:
        pickle.dump(forest, f)
    print(f"     Saved → {save_path}")
    return forest



def train_cql(tensors, epochs, gamma, alpha, output_dir):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import TensorDataset, DataLoader

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    S  = torch.tensor(tensors["states"])
    A  = torch.tensor(tensors["actions"])
    R  = torch.tensor(tensors["rewards"])
    NS = torch.tensor(tensors["next_states"])
    D  = torch.tensor(tensors["dones"])

    batch_size = min(128, len(S))
    loader = DataLoader(
        TensorDataset(S, A, R, NS, D),
        batch_size=batch_size, shuffle=True, drop_last=True,
    )

    # Q-network: takes (state ‖ action) → scalar Q-value
    def build_q_network():
        return nn.Sequential(
            nn.Linear(STATE_DIM + ACTION_DIM, 256),
            nn.LayerNorm(256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 1),
        ).to(device)

    q_online = build_q_network()
    q_target = build_q_network()
    q_target.load_state_dict(q_online.state_dict())

    optimiser       = torch.optim.Adam(q_online.parameters(), lr=3e-4, weight_decay=1e-5)
    soft_update_tau = 0.005
    n_combos        = 2 ** ACTION_DIM  # 64

    # Pre-build the full discrete action space on the right device
    action_space = torch.tensor([
        [(idx >> bit) & 1 for bit in range(ACTION_DIM - 1, -1, -1)]
        for idx in range(n_combos)
    ], dtype=torch.float32, device=device)

    for epoch in range(1, epochs + 1):
        q_online.train()
        total_bellman = total_cql = 0.0

        for s_b, a_b, r_b, ns_b, d_b in loader:
            s_b, a_b, r_b, ns_b, d_b = [x.to(device) for x in (s_b, a_b, r_b, ns_b, d_b)]
            bs = s_b.shape[0]

            # ── Bellman target (no gradient) ─────────────────────────────────
            with torch.no_grad():
                # Evaluate Q(s', a') for every possible action a'
                ns_tiled = ns_b.unsqueeze(1).expand(-1, n_combos, -1).reshape(-1, STATE_DIM)
                a_tiled  = action_space.unsqueeze(0).expand(bs, -1, -1).reshape(-1, ACTION_DIM)
                q_all_next = q_target(torch.cat([ns_tiled, a_tiled], dim=-1))
                q_best_next = q_all_next.reshape(bs, n_combos).max(dim=1).values
                bellman_target = r_b + gamma * q_best_next * (1.0 - d_b)

            q_data = q_online(torch.cat([s_b, a_b], dim=-1)).squeeze(-1)
            bellman_loss = F.mse_loss(q_data, bellman_target)

            # ── CQL conservative penalty ──────────────────────────────────────
            # Compute Q(s, a) for all 64 random actions, then penalise high values
            s_tiled  = s_b.unsqueeze(1).expand(-1, n_combos, -1).reshape(-1, STATE_DIM)
            a_tiled  = action_space.unsqueeze(0).expand(bs, -1, -1).reshape(-1, ACTION_DIM)
            q_all    = q_online(torch.cat([s_tiled, a_tiled], dim=-1)).reshape(bs, n_combos)
            cql_loss = torch.logsumexp(q_all, dim=1).mean() - q_data.mean()

            loss = bellman_loss + alpha * cql_loss
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(q_online.parameters(), max_norm=1.0)
            optimiser.step()

            # Soft-update the target network
            for online_p, target_p in zip(q_online.parameters(), q_target.parameters()):
                target_p.data.copy_(
                    soft_update_tau * online_p.data + (1 - soft_update_tau) * target_p.data
                )

            total_bellman += bellman_loss.item()
            total_cql     += cql_loss.item()

        if epoch % max(1, epochs // 5) == 0:
            nb = len(loader)
            print(f"     Epoch {epoch:3d}/{epochs}  "
                  f"Bellman = {total_bellman/nb:.4f}  "
                  f"CQL = {total_cql/nb:.4f}")

    q_online.eval()
    all_states     = S.to(device)
    policy_actions = []

    with torch.no_grad():
        for start in range(0, len(all_states), 256):
            s_chunk  = all_states[start : start + 256]
            chunk_n  = s_chunk.shape[0]
            s_rep    = s_chunk.unsqueeze(1).expand(-1, n_combos, -1).reshape(-1, STATE_DIM)
            a_rep    = action_space.unsqueeze(0).expand(chunk_n, -1, -1).reshape(-1, ACTION_DIM)
            q_vals   = q_online(torch.cat([s_rep, a_rep], dim=-1)).reshape(chunk_n, n_combos)
            best_idx = q_vals.argmax(dim=1)
            policy_actions.append(action_space[best_idx].cpu().numpy())

    policy_actions   = np.concatenate(policy_actions, axis=0)
    clinician_actions = tensors["actions"]

    print("\n     Learned Policy vs Clinician Decisions:")
    print(f"     {'Drug Category':<16} {'Clinician':>10} {'Policy':>9} {'Agreement':>11}")

    for j, drug_name in enumerate(DRUG_FEATURES):
        clin_rate   = clinician_actions[:, j].mean()
        policy_rate = policy_actions[:, j].mean()
        agree_rate  = (clinician_actions[:, j] == policy_actions[:, j]).mean()
        print(f"     {drug_name:<16} {clin_rate:>9.1%} {policy_rate:>8.1%} {agree_rate:>10.1%}")

    save_path = os.path.join(output_dir, "cql_model.pt")
    torch.save({"q_net": q_online.state_dict()}, save_path)
    return q_online


def run_offline_rl(df, rl_epochs, cql_alpha, output_dir, torch_available):
    tensors = prepare_tensors(df)

    if torch_available:
        train_bc(tensors, epochs=rl_epochs, output_dir=output_dir)

    train_fqi(tensors, n_iter=10, gamma=0.99, output_dir=output_dir)

    if torch_available:
        train_cql(tensors, epochs=rl_epochs, gamma=0.99,
                  alpha=cql_alpha, output_dir=output_dir)



def make_plots(df, output_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle("PharmaDoc — Dataset Overview", fontsize=14, fontweight="bold")

    # 1. Length of stay distribution (per stay, not per row)
    ax = axes[0, 0]
    stay_los = df.groupby("icustay_id")["los_hours"].first()
    (stay_los / 24).clip(upper=30).hist(bins=25, ax=ax, color="#4C8BF5", edgecolor="white")
    ax.set_title("ICU  Stay (days)")
    ax.set_xlabel("Days"); ax.set_ylabel("Stays")

    # 2. Reward distribution
    ax = axes[0, 1]
    df["reward"].hist(bins=15, ax=ax, color="#34A853", edgecolor="white")
    ax.set_title("Reward per Timestep")
    ax.set_xlabel("Reward"); ax.set_ylabel("Timesteps")
    ax.axvline(0, color="black", linewidth=1.2, linestyle="--")

    # 3. Drug category usage rates
    ax = axes[0, 2]
    rates = df[ACTION_COLS].mean().rename(
        lambda c: c.replace("action_", "")
    ).sort_values()
    rates.plot.barh(ax=ax, color="#FBBC04", edgecolor="white")
    ax.set_title("Drug Category Usage Rate")
    ax.set_xlabel("Fraction of timesteps")
    ax.axvline(0.5, color="gray", linestyle="--", linewidth=0.8)

    # 4. Lab feature coverage
    ax = axes[1, 0]
    coverage = df[STATE_COLS].notna().mean().rename(
        lambda c: c.replace("state_", "")
    ).sort_values()
    coverage.plot.barh(ax=ax, color="#EA4335", edgecolor="white")
    ax.set_title("Lab Feature Coverage (non-NaN %)")
    ax.set_xlabel("Fraction of timesteps")
    ax.set_xlim(0, 1)

    # 5. Mean reward over timestep index
    ax = axes[1, 1]
    mean_reward_by_step = df.groupby("timestep")["reward"].mean()
    ax.plot(mean_reward_by_step.index, mean_reward_by_step.values,
            color="#4C8BF5", linewidth=2)
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_title("Mean Reward vs Timestep Index")
    ax.set_xlabel("Timestep (4-hr bins)"); ax.set_ylabel("Mean reward")




def main():
    parser = argparse.ArgumentParser(
        description="reads from rl_transitions.csv",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--transitions", type=str, default=r"D:\Semester IV projects\Pharmaco\dataset_files\rl_transitions.csv",
        help="Path to rl_transitions.csv (produced by icu_dataset_generator.py)",
    )
    parser.add_argument(
        "--output_dir", type=str, default=r"D:\Semester IV projects\phm",
        help="Where to save trained models (default: same folder as the CSV)",
    )
    parser.add_argument("--rl_epochs",  type=int,   default=50,
                        help="Training epochs for BC and CQL (default: 50)")
    parser.add_argument("--cql_alpha",  type=float, default=1.0,
                        help="CQL conservatism weight (default: 1.0)")
    parser.add_argument("--skip_rl",   action="store_true",
                        help="Only run baseline models, skip offline RL")
    parser.add_argument("--no_plots",  action="store_true",
                        help="Disable matplotlib visualisations")
    args = parser.parse_args()

    torch_available = check_deps()

    # Output directory defaults to the folder that contains the CSV
    output_dir = args.output_dir or os.path.dirname(os.path.abspath(args.transitions))
    os.makedirs(output_dir, exist_ok=True)



    # ── Load dataset ──────────────────────────────────────────────────────────
    df = load_transitions(args.transitions)

    # ── Baseline models ───────────────────────────────────────────────────────
    run_baseline(df, output_dir)

    # ── Offline RL ────────────────────────────────────────────────────────────
    if not args.skip_rl:
        run_offline_rl(df, args.rl_epochs, args.cql_alpha, output_dir, torch_available)


    # ── Plots ─────────────────────────────────────────────────────────────────
    if not args.no_plots:
        make_plots(df, output_dir)

    print(f"  Transitions used : {len(df):,}")
    print(f"  ICU stays        : {df['icustay_id'].nunique()}")
    print(f"  ICU death rate   : {df.groupby('icustay_id')['icu_death'].first().mean():.1%}")
    print(f"  Mean reward      : {df['reward'].mean():.4f}")

if __name__ == "__main__":
    main()

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import torch
import torch.nn as nn
import torch.optim as optim
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import warnings
import sys
import os

warnings.filterwarnings('ignore')

# Seeds for multi-run analysis
SEEDS = [42, 123, 456, 789, 1024]

def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)

# --- Data Loading and Prep ---

def load_superconductivity() -> Tuple[pd.DataFrame, pd.Series]:
    print("Fetching Superconductivity dataset from OpenML...")
    data = fetch_openml(data_id=44006, as_frame=True, parser='auto')
    df = data.data
    target = data.target.astype(float)
    target.name = 'critical_temp'
    return df, target

@dataclass
class ClientConfig:
    name: str
    feature_indices: List[int]
    feature_names: List[str]

def create_vfl_partitions(feature_names: List[str]) -> Dict[str, ClientConfig]:
    atomic_structure_keywords = ['atomic_mass', 'atomic_radius', 'Density']
    electronic_keywords = ['fie', 'ElectronAffinity', 'Valence']
    
    client_a_indices = []
    client_a_names = []
    client_b_indices = []
    client_b_names = []
    client_c_indices = []
    client_c_names = []

    for idx, fname in enumerate(feature_names):
        fname_lower = fname.lower()
        if any(kw.lower() in fname_lower for kw in atomic_structure_keywords):
            client_a_indices.append(idx)
            client_a_names.append(fname)
        elif any(kw.lower() in fname_lower for kw in electronic_keywords):
            client_b_indices.append(idx)
            client_b_names.append(fname)
        else:
            client_c_indices.append(idx)
            client_c_names.append(fname)

    return {
        'client_a': ClientConfig(name='Atomic Structure', feature_indices=client_a_indices, feature_names=client_a_names),
        'client_b': ClientConfig(name='Electronic Properties', feature_indices=client_b_indices, feature_names=client_b_names),
        'client_c': ClientConfig(name='Thermodynamic', feature_indices=client_c_indices, feature_names=client_c_names)
    }

class DataPreparator:
    def __init__(self, X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, seed: int = 42):
        self.X = X.values
        self.y = y.values
        self.feature_names = X.columns.tolist()
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=seed
        )
        self.scaler = StandardScaler()
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)

    def get_client_data(self, client_config: ClientConfig) -> Tuple[np.ndarray, np.ndarray]:
        indices = client_config.feature_indices
        return self.X_train_scaled[:, indices], self.X_test_scaled[:, indices]

# --- VFL Classes ---

class VFLClient(nn.Module):
    def __init__(self, input_dim: int, output_dim: int = 1):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim, bias=False)
        nn.init.xavier_uniform_(self.linear.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)

class VFLCoordinator(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1))

    def aggregate(self, partial_outputs: List[torch.Tensor]) -> torch.Tensor:
        aggregated = torch.zeros_like(partial_outputs[0])
        for output in partial_outputs:
            aggregated += output
        return aggregated + self.bias

class VFLPipeline:
    def __init__(self, partitions: Dict[str, ClientConfig], learning_rate: float = 0.01):
        self.partitions = partitions
        self.learning_rate = learning_rate
        self.clients = {cid: VFLClient(len(conf.feature_indices)) for cid, conf in partitions.items()}
        self.coordinator = VFLCoordinator()
        
        all_params = []
        for client in self.clients.values():
            all_params.extend(list(client.parameters()))
        all_params.append(self.coordinator.bias)
        
        self.optimizer = optim.SGD(all_params, lr=learning_rate)
        self.criterion = nn.MSELoss()

    def train_epoch(self, X_full_train: np.ndarray, y_train: np.ndarray, batch_size=256) -> float:
        n_samples = len(X_full_train)
        indices = np.random.permutation(n_samples)
        total_loss = 0.0
        n_batches = 0 
        
        y_train_tensor = torch.FloatTensor(y_train).unsqueeze(1)

        for start_idx in range(0, n_samples, batch_size):
            end_idx = min(start_idx + batch_size, n_samples)
            batch_indices = indices[start_idx:end_idx]
            
            y_batch = y_train_tensor[batch_indices]
            
            partial_outputs = []
            for cid, client in self.clients.items():
                indices_client = self.partitions[cid].feature_indices
                X_batch_client = torch.FloatTensor(X_full_train[batch_indices, :][:, indices_client])
                partial_outputs.append(client(X_batch_client))
            
            predictions = self.coordinator.aggregate(partial_outputs)
            loss = self.criterion(predictions, y_batch)
            
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            n_batches += 1
            
        return total_loss / n_batches

    def evaluate(self, X_full_val: np.ndarray, y_val: np.ndarray) -> float:
        partial_outputs = []
        for cid, client in self.clients.items():
            indices_client = self.partitions[cid].feature_indices
            X_client = torch.FloatTensor(X_full_val[:, indices_client])
            with torch.no_grad():
                partial_outputs.append(client(X_client))
        
        with torch.no_grad():
            predictions = self.coordinator.aggregate(partial_outputs)
            
        return mean_squared_error(y_val, predictions.numpy().flatten())

# --- Main Analysis ---

def main():
    print("Starting Privacy/Sensitivity Analysis (Multi-Seed)...")
    X_df, y = load_superconductivity()
    partitions = create_vfl_partitions(X_df.columns.tolist())

    learning_rates = [0.1, 0.05, 0.01, 0.005, 0.001]
    epochs_list = [50, 100, 150, 200]

    results = []

    print(f"\nGrid Search Configuration:")
    print(f"  Learning Rates: {learning_rates}")
    print(f"  Epochs: {epochs_list}")
    print(f"  Seeds: {SEEDS}")
    print("-" * 70)

    for lr in learning_rates:
        for epochs in epochs_list:
            print(f"Testing LR={lr}, Epochs={epochs}...", end="", flush=True)

            seed_mses = []
            diverge_count = 0

            for seed in SEEDS:
                set_seed(seed)
                data_prep = DataPreparator(X_df, y, seed=seed)
                pipeline = VFLPipeline(partitions, learning_rate=lr)

                diverged = False
                for epoch in range(epochs):
                    loss = pipeline.train_epoch(data_prep.X_train_scaled, data_prep.y_train)
                    if np.isnan(loss) or loss > 1e6:
                        diverged = True
                        break

                if diverged:
                    diverge_count += 1
                else:
                    mse = pipeline.evaluate(data_prep.X_test_scaled, data_prep.y_test)
                    seed_mses.append(mse)

            if diverge_count == len(SEEDS):
                mean_mse = float('inf')
                std_mse = 0.0
                status = "DIVERGED"
            else:
                mean_mse = np.mean(seed_mses)
                std_mse = np.std(seed_mses)
                status = "CONVERGED"

            print(f" {status} (MSE: {mean_mse:.2f} ± {std_mse:.2f})")

            results.append({
                'Learning Rate': lr,
                'Epochs': epochs,
                'MSE_mean': mean_mse,
                'MSE_std': std_mse,
                'Status': status,
                'n_converged': len(seed_mses)
            })

    # Save results
    with open('analysis_results.txt', 'w') as f:
        f.write("Hyperparameter Sensitivity Analysis Results (Multi-Seed)\n")
        f.write("Dataset: Superconductivity\n")
        f.write(f"Seeds: {SEEDS}\n")
        f.write("=" * 75 + "\n")
        f.write(f"{'LR':<10} | {'Epochs':<8} | {'MSE (mean ± std)':<22} | {'Status':<10} | {'N':<3}\n")
        f.write("-" * 75 + "\n")
        for res in results:
            mse_str = f"{res['MSE_mean']:.2f} ± {res['MSE_std']:.2f}" if res['MSE_mean'] != float('inf') else "inf"
            f.write(f"{res['Learning Rate']:<10} | {res['Epochs']:<8} | {mse_str:<22} | {res['Status']:<10} | {res['n_converged']}/{len(SEEDS)}\n")

    print("\nAnalysis complete. Results saved to analysis_results.txt")

if __name__ == "__main__":
    main()

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split
import pytorch_lightning as pl
import pandas as pd
import numpy as np
import time
import argparse
import os
import json
from pathlib import Path

from trainer import *
from data import *
from plotter import Plotter


def parse_args():
    """
    Parse command-line arguments for training and inference.

    Returns
    -------
    argparse.Namespace
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(description="MLP Training and Inference")
    parser.add_argument("--device", type=str, choices=["cpu", "gpu", "auto"], default="auto",
                        help="Choose device: cpu, gpu, or auto (default: auto)")
    parser.add_argument("inputs", type=str, nargs="*", default=["state_energyloss.csv"],
                        help="One or more input CSV files")
    parser.add_argument("--max_epochs", type=int, default=50,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=256,
                        help="Batch size for DataLoader")
    parser.add_argument("--outdir", type=str, default="outputs/local",
                        help="Directory to save models and plots")
    parser.add_argument("--end_name", type=str, default="",
                        help="Optional suffix to append to output files (default: none)")
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Learning rate for optimizer")
    parser.add_argument("--dropout", type=float, default=0.1,
                        help="Dropout rate for the MLP model (default: 0.1)")
    parser.add_argument("--no_train", action="store_true",
                        help="Skip training and only run inference using a saved model")
    parser.add_argument("--enable_progress_bar", action="store_true",
                        help="Enable progress bar during training (default: disabled)")
    return parser.parse_args()


class EnergyLossDataset(Dataset):
    """
    PyTorch Dataset for energy loss regression.

    Each sample:
        - features: [x, y, p, tx, ty]
        - particleType: int
        - deltaE: float (target)

    Optional normalization using precomputed stats.
    """

    def __init__(
        self,
        features,
        particleTypes,
        deltaEs,
        normalize=True,
        stats=None,
    ):
        assert len(features) == len(particleTypes) == len(deltaEs)

        self.features = np.asarray(features, dtype=np.float32)
        self.particleTypes = np.asarray(particleTypes, dtype=np.int64)
        self.deltaEs = np.asarray(deltaEs, dtype=np.float32)

        self.feature_dim = self.features.shape[1]

        self.normalize = normalize

        # -----------------------------
        # stats (x, y, p, tx, ty，deltaE)
        # -----------------------------
        if stats is None:
            self.stats = {
                **{f"f{i}_mean": 0.0 for i in range(self.feature_dim)},
                **{f"f{i}_std": 1.0 for i in range(self.feature_dim)},
                "deltaE_mean": 0.0,
                "deltaE_std": 1.0,
            }
        else:
            self.stats = stats

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        """
        Returns
        -------
        x : torch.FloatTensor [5]
        particleType : torch.LongTensor []
        deltaE : torch.FloatTensor []
        """

        x = self.features[idx].copy()
        ptype = self.particleTypes[idx]
        dE = self.deltaEs[idx]

        # -----------------------------
        # normalization
        # -----------------------------
        if self.normalize:
            for i in range(self.feature_dim):
                key_mean = f"f{i}_mean"
                key_std = f"f{i}_std"
                x[i] = (x[i] - self.stats[key_mean]) / self.stats[key_std]

            dE = (dE - self.stats["deltaE_mean"]) / self.stats["deltaE_std"]

        return (
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(ptype, dtype=torch.long),
            torch.tensor(dE, dtype=torch.float32),
        )

def main():
    args = parse_args()

    outDir = args.outdir
    maxEpochs = args.max_epochs
    batchSize = args.batch_size
    end_name = args.end_name

    doTraining = not args.no_train

    os.makedirs(outDir, exist_ok=True)

    # --------------------------------------------------
    # Load data from CSV files
    print("\n\nLoading data...")

    startT_data = time.time()

    features_all = []
    particleTypes_all = []
    targets_all = []

    for fname in args.inputs:
        print(f"Loading data from {fname} ...")
        features, particleTypes, deltaEs = read_energy_loss_data(fname)
        features_all.append(features)
        particleTypes_all.append(particleTypes)
        targets_all.append(deltaEs)

    # Concatenate all files
    features_all = np.concatenate(features_all, axis=0).astype(np.float32)
    particleTypes_all = np.concatenate(particleTypes_all, axis=0).astype(np.int64)
    targets_all = np.concatenate(targets_all, axis=0).astype(np.float32)

    feature_dim = features_all.shape[1]

    print(f"\nLoaded {len(targets_all)} samples")

    # Paths for normalization statistics
    norm_stats_out_path = os.path.join(outDir, "norm_stats.json")

    # Load or compute normalization statistics
    train_size = int(0.8 * len(features_all))
    val_size = len(features_all) - train_size

    indices = np.random.RandomState(42).permutation(len(features_all))

    train_idx = indices[:train_size]
    val_idx = indices[train_size:]

    train_features = features_all[train_idx]
    train_ptype = particleTypes_all[train_idx]
    train_targets = targets_all[train_idx]

    val_features = features_all[val_idx]
    val_ptype = particleTypes_all[val_idx]
    val_targets = targets_all[val_idx]

    BASE_DIR = Path(__file__).resolve().parent
    NETS_DIR = BASE_DIR / "nets"

    if args.no_train:
        print("\n=== Inference mode: loading normalization stats from nets/ ===")

        stats_path = NETS_DIR / "norm_stats.json"

        if not stats_path.exists():
            raise FileNotFoundError(f"Normalization stats not found: {stats_path}")

        with open(stats_path, "r") as f:
            norm_stats = json.load(f)

        print("Loaded normalization stats from nets/")
    else:
        print("\n=== Computing normalization statistics ===")

        feature_means = train_features.mean(axis=0)
        feature_stds = train_features.std(axis=0)

        norm_stats = {}

        for i in range(feature_dim):
            norm_stats[f"f{i}_mean"] = float(feature_means[i])
            norm_stats[f"f{i}_std"] = float(feature_stds[i])

        norm_stats["deltaE_mean"] = float(train_targets.mean())
        norm_stats["deltaE_std"] = float(train_targets.std())

        print("\n=== Feature statistics ===")
        for i in range(feature_dim):
            print(
                f"f{i}: mean={norm_stats[f'f{i}_mean']:.6g}, "
                f"std={norm_stats[f'f{i}_std']:.6g}"
            )

        print("\n=== Target statistics ===")
        print(f"deltaE: mean={norm_stats['deltaE_mean']:.6g}, std={norm_stats['deltaE_std']:.6g}")

        # Save normalization
        with open(norm_stats_out_path, "w") as f:
            json.dump(norm_stats, f, indent=2)

        print("\nSaved normalization stats to:")
        print(norm_stats_out_path)

        print("=========================================\n")

    train_set = EnergyLossDataset(
        train_features,
        train_ptype,
        train_targets,
        normalize=True,
        stats=norm_stats
    )

    val_set = EnergyLossDataset(
        val_features,
        val_ptype,
        val_targets,
        normalize=True,
        stats=norm_stats
    )

    print(f"\nTrain size: {train_size}")
    print(f"Validation size: {val_size}")

    # DataLoaders
    train_loader = DataLoader(train_set, batch_size=batchSize, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batchSize, shuffle=False)

    # Check sample
    x_cont, particleTypes, targets = next(iter(train_loader))

    print("x_cont shape:", x_cont.shape)
    print("particleType shape:", particleTypes.shape)
    print("target shape:", targets.shape)

    endT_data = time.time()

    print(f"\nLoading data took {endT_data - startT_data:.2f} s\n")

    # Plotter
    plotter = Plotter(print_dir=outDir, end_name=end_name)

    # Model
    model = EnergyLossMLP(
        input_dim=feature_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        lr=args.lr,
        dropout=args.dropout
    )

    # Loss tracker
    loss_tracker = LossTracker()

    # Training
    if doTraining:
        # Device selection
        if args.device == "cpu":
            accelerator, devices = "cpu", 1
        elif args.device == "gpu":
            if torch.cuda.is_available():
                accelerator, devices = "gpu", 1
            else:
                print("GPU requested but not available. Falling back to CPU.")
                accelerator, devices = "cpu", 1
        elif args.device == "auto":
            if torch.cuda.is_available():
                accelerator, devices = "gpu", "auto"
            else:
                accelerator, devices = "cpu", 1
        else:
            raise ValueError(f"Unknown device option: {args.device}")

        print(f"Using accelerator={accelerator}, devices={devices}")
        trainer = pl.Trainer(
            accelerator=accelerator,
            devices=devices,
            strategy="auto",
            max_epochs=maxEpochs,
            enable_progress_bar=args.enable_progress_bar,
            log_every_n_steps=100,
            enable_checkpointing=False,
            check_val_every_n_epoch=1,
            num_sanity_val_steps=0,
            gradient_clip_val=1.0,
            logger=False,
            callbacks=[loss_tracker]
        )

        print('\n\nTraining...')
        startT_train = time.time()
        trainer.fit(model, train_loader, val_loader)
        endT_train = time.time()

        print(f'Training took {(endT_train - startT_train) / 60:.2f} minutes \n\n')

        plotter.plotTrainLoss(loss_tracker)

        # Save TorchScript model
        model.to("cpu")
        scripted_model = torch.jit.script(model)
        model_path = f"{outDir}/energy_loss_mlp_{end_name}.pt"
        scripted_model.save(model_path)
        print(f"Saved model to: {model_path}")

    # Load model
    BASE_DIR = Path(__file__).resolve().parent

    model_file = (
        Path(outDir) / f"energy_loss_mlp_{end_name}.pt"
        if doTraining
        else BASE_DIR / "nets" / "energy_loss_mlp_default.pt"
    )

    model_file = model_file.resolve()
    print("Loading model from:", model_file)

    if not model_file.exists():
        raise FileNotFoundError(f"Model file not found: {model_file}")

    model = torch.jit.load(model_file)
    model.eval()

    # Run Inference
    print("\nRunning inference...")

    startT_test = time.time()

    all_preds = []
    all_targets = []
    all_sigmas = []
    
    with torch.no_grad():
        for feature, particleType, target in val_loader:
            #pred = model(feature, particleType)
            #all_preds.append(pred.cpu())
            mu, log_var = model(feature, particleType)
            sigma = torch.exp(0.5 * log_var)
            all_preds.append(mu.cpu())
            all_sigmas.append(sigma.cpu())
            all_targets.append(target.cpu())

    endT_test = time.time()

    print(
        f"\nInference with {val_size} samples took "
        f"{endT_test - startT_test:.2f} s\n"
    )

    # Concatenate outputs
    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)
    all_sigmas = torch.cat(all_sigmas)

    print("Predictions shape:", all_preds.shape)
    print("Targets shape:", all_targets.shape)

    # Example metrics
    mse = torch.mean((all_preds - all_targets) ** 2)
    mae = torch.mean(torch.abs(all_preds - all_targets))

    print(f"MSE = {mse:.6f}")
    print(f"MAE = {mae:.6f}")

    # --------------------------------------------------
    # Denormalize predictions and targets
    def denormalize_deltaE(x, mean, std):
        return x * std + mean

    def denormalize_sigma(x, std):
        return x * std

    all_preds_denorm = denormalize_deltaE(all_preds, norm_stats["deltaE_mean"], norm_stats["deltaE_std"])
    all_targets_denorm = denormalize_deltaE(all_targets, norm_stats["deltaE_mean"], norm_stats["deltaE_std"])
    all_sigmas_denorm = denormalize_sigma(all_sigmas, norm_stats["deltaE_std"])

    # Generate comparison plots
    plotter.plot_diff(all_targets_denorm, all_preds_denorm)
    plotter.plot_pred_target(all_targets_denorm, all_preds_denorm)
    plotter.plot_residual_vs_sigma(all_targets_denorm, all_preds_denorm, all_sigmas_denorm)
    plotter.plot_standardized_residual(all_targets_denorm, all_preds_denorm, all_sigmas_denorm)

    print("target mean =", all_targets_denorm.mean())
    print("target std  =", all_targets_denorm.std())

    print("pred mean   =", all_preds_denorm.mean())
    print("pred std    =", all_preds_denorm.std())

    # Print sample predictions
    print("\nSample predictions:")

    for i in range(min(10, all_preds_denorm.size(0))):
        print(
            f"Sample {i}: "
            f"Pred={all_preds_denorm[i].item():.6f}, "
            f"Target={all_targets_denorm[i].item():.6f}, "
            f"Sigma={all_sigmas_denorm[i].item():.6f}"
        )


if __name__ == "__main__":

    main()

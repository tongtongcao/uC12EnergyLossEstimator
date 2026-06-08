import os
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score
import matplotlib.colors as colors
from matplotlib.lines import Line2D

plt.rcParams.update({
    'font.size': 15,
    'legend.edgecolor': 'white',
    'xtick.minor.visible': True,
    'ytick.minor.visible': True,
    'axes.linewidth': 2,
    'lines.linewidth': 3
})


class Plotter:
    """
    Utility class for plotting training losses, prediction probabilities,
    and classification metrics (TPR/TNR, Precision/Recall/F1) versus thresholds.
    """
    def __init__(self, print_dir='', end_name=''):
        """
        Parameters
        ----------
        print_dir : str
            Directory to save plots.
        end_name : str
            Optional suffix for plot filenames.
        """
        self.print_dir = print_dir
        self.end_name = end_name

    def plotTrainLoss(self, tracker):
        """
        Plot training and validation loss over epochs.

        Parameters
        ----------
        tracker : LossTracker
            Callback object containing train_losses and val_losses.
        """

        print("loss for training at the last epoche: ", tracker.train_losses[len(tracker.train_losses) - 1])
        print("loss for validation at the last epoche: ", tracker.val_losses[len(tracker.val_losses) - 1])

        train_losses = tracker.train_losses
        val_losses = tracker.val_losses

        plt.figure(figsize=(20, 20))
        plt.plot(train_losses, label='Train', color='royalblue')
        plt.plot(val_losses, label='Test', color='firebrick')
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.yscale('log')
        plt.legend()
        plt.tight_layout()

        os.makedirs(self.print_dir, exist_ok=True)
        outname = f"{self.print_dir}/loss_{self.end_name}.png"
        plt.savefig(outname)
        plt.close()

    def plot_pred_target(self, targets, preds):
        """
        Predicted vs target scatter plot.

        Parameters
        ----------
        targets : torch.Tensor
        preds : torch.Tensor
        """

        preds = preds.detach().cpu().numpy()
        targets = targets.detach().cpu().numpy()

        #min_v = min(targets.min(), preds.min())
        #max_v = max(targets.max(), preds.max())

        #xmin, xmax = 0, 4
        #ymin, ymax = 0, 4
        xmin, xmax = -0.5, 1.5
        ymin, ymax = -0.5, 1.5

        plt.figure()

        plt.hist2d(
            targets,
            preds,
            bins=100,
            cmap="viridis",
            range = [[xmin, xmax], [ymin, ymax]],
            norm=colors.LogNorm()
        )

        plt.plot([xmin, xmax], [ymin, ymax], "r--", linewidth=2)

        plt.colorbar()
        plt.xlabel("True")
        plt.ylabel("Predicted")
        plt.title("Prediction vs Target")
        plt.grid(True)

        outname = f"{self.print_dir}/pred_vs_true_{self.end_name}.png"
        plt.savefig(outname, dpi=200, bbox_inches="tight")
        plt.close()


    def plot_diff(self, targets,  preds, bins=100):
        """
        Plot residual distribution (pred - target).

        Parameters
        ----------
        preds : torch.Tensor
        targets : torch.Tensor
        bins : int
        """

        preds = preds.detach().cpu().numpy()
        targets = targets.detach().cpu().numpy()

        diff = preds - targets

        plt.figure()

        plt.hist(diff, bins=bins, range=(-1, 1), alpha=0.75)

        mean = diff.mean()
        std = diff.std()

        print("mean: ", mean)
        print("std: ", std)

        plt.axvline(mean, color="r", linestyle="--")
        #plt.axvline(mean - std, color="g", linestyle="--")
        #plt.axvline(mean + std, color="g", linestyle="--", label=f"±1σ")

        mean_proxy = Line2D([0], [0], color='none', label=f"mean = {mean:.4f}")
        std_proxy = Line2D([0], [0], color='none', label=f"std = {std:.4f}")

        plt.legend(handles=[mean_proxy, std_proxy], loc="upper right", fontsize=9, frameon=True, handlelength=1.0, handletextpad=0.4, borderpad=0.3, labelspacing=0.2)

        plt.xlabel("Pred - True")
        plt.ylabel("Counts")
        plt.title("Residual Distribution")

        #plt.legend()
        plt.grid(True)

        outname = os.path.join(self.print_dir, f"diff_{self.end_name}.png")
        plt.savefig(outname, dpi=200)
        plt.close()

    def plot_residual_vs_sigma(self, targets, preds, sigmas, bins=100):
        """
        Plot residual (pred - target) vs predicted sigma.

        Parameters
        ----------
        targets : torch.Tensor
        preds : torch.Tensor
        sigmas : torch.Tensor
        bins : int
        """

        preds = preds.detach().cpu().numpy()
        targets = targets.detach().cpu().numpy()
        sigmas = sigmas.detach().cpu().numpy()

        residual = preds - targets

        plt.figure(figsize=(7, 6))

        xmin, xmax = 0, 0.3
        ymin, ymax = -1, 1

        plt.hist2d(
            sigmas,
            residual,
            bins=bins,
            cmap="viridis",
            range=[[xmin, xmax], [ymin, ymax]],
            norm=colors.LogNorm()
        )

        plt.colorbar(label="Counts")

        plt.xlabel("Predicted σ")
        plt.ylabel("Residual (Pred - True)")
        plt.title("Residual vs Predicted Uncertainty")

        # line for y = 0
        #plt.axhline(0, color="red", linestyle="--", linewidth=2)

        # slope ±1 lines
        x_line = np.linspace(xmin, xmax, 200)
        plt.plot(x_line, x_line, 'r--', linewidth=2, label='residual = +σ')
        plt.plot(x_line, -x_line, 'r--', linewidth=2, label='residual = -σ')

        plt.legend()
        plt.grid(True, alpha=0.3)

        outname = os.path.join(
            self.print_dir,
            f"residual_vs_sigma_{self.end_name}.png"
        )
        plt.savefig(outname, dpi=200, bbox_inches="tight")
        plt.close()

    def plot_standardized_residual(self, targets, preds, sigmas, bins=100):
        preds = preds.detach().cpu().numpy()
        targets = targets.detach().cpu().numpy()
        sigmas = sigmas.detach().cpu().numpy()

        z = (preds - targets) / sigmas

        plt.figure()

        plt.hist(
            z,
            bins=bins,
            range=(-5, 5),
            alpha=0.7
        )

        x = np.linspace(-5, 5, 500)
        y = (
                1.0 / np.sqrt(2 * np.pi)
                * np.exp(-0.5 * x ** 2)
        )

        #plt.plot(x, y, 'r--', lw=2, label='N(0,1)')

        mean = z.mean()
        std = z.std()

        print("mean: ", mean)
        print("std: ", std)

        #plt.axvline(mean, color="r", linestyle="--")
        # plt.axvline(mean - std, color="g", linestyle="--")
        # plt.axvline(mean + std, color="g", linestyle="--", label=f"±1σ")

        mean_proxy = Line2D([0], [0], color='none', label=f"mean = {mean:.4f}")
        std_proxy = Line2D([0], [0], color='none', label=f"std = {std:.4f}")

        plt.legend(handles=[mean_proxy, std_proxy], loc="upper right", fontsize=9, frameon=True, handlelength=1.0,
                   handletextpad=0.4, borderpad=0.3, labelspacing=0.2)

        plt.xlabel("(Pred-True)/σ")
        plt.ylabel("Counts")

        outname = os.path.join(
            self.print_dir,
            f"standardized_residual_{self.end_name}.png"
        )

        plt.savefig(outname, dpi=200)
        plt.close()


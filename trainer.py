import torch
from torch import nn
import torch.nn.functional as F
import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback

class EnergyLossMLP(pl.LightningModule):
    def __init__(
        self,
        input_dim=9,
        num_particleTypes=2,
        particle_emb_dim=4,
        hidden_dim=64,
        num_layers=3,
        lr=1e-3,
        dropout=0.1,
    ):
        """
        MLP for predicting particle energy loss (deltaE).

        Continuous features
        -------------------
            x, y,
            p, tx, ty,

        Particle type
        -------------
            integer ID

        Output
        ------
            deltaE > 0
        """

        super().__init__()

        self.save_hyperparameters()

        self.lr = lr

        # Particle embedding
        self.particle_embedding = nn.Embedding(num_particleTypes, particle_emb_dim)

        # MLP backbone
        layers = []

        in_dim = input_dim + particle_emb_dim

        for _ in range(num_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            #layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = hidden_dim

        self.backbone = nn.Sequential(*layers)

        self.mu_head = nn.Linear(hidden_dim, 1)
        self.log_var_head = nn.Linear(hidden_dim, 1)

    def forward(self, x_cont, particleType):

        particleType = particleType.long()
        p_emb = self.particle_embedding(particleType)

        x = torch.cat([x_cont, p_emb], dim=-1)

        h = self.backbone(x)

        mu = self.mu_head(h).squeeze(-1)

        log_var = self.log_var_head(h).squeeze(-1)

        # numerical stability
        log_var = torch.clamp(log_var, -7.0, 3.0)

        return mu, log_var

    def _compute_loss(self, mu, log_var, target):

        precision = torch.exp(-log_var)

        loss = 0.5 * (log_var + (target - mu) ** 2 * precision)

        #loss = 0.5 * ((target - mu) ** 2 * precision)

        return loss.mean()

    def training_step(self, batch, batch_idx):

        x_cont, particleType, target_deltaE = batch

        mu, log_var = self(x_cont, particleType)

        loss = self._compute_loss(mu, log_var, target_deltaE)

        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)

        return loss

    def validation_step(self, batch, batch_idx):

        x_cont, particleType, target_deltaE = batch

        mu, log_var = self(x_cont, particleType)

        loss = self._compute_loss(mu, log_var, target_deltaE)

        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        
    def configure_optimizers(self):
        """
        Configure optimizer and learning rate scheduler.

        Returns
        -------
        dict
            Dictionary containing the optimizer and learning rate scheduler.
        """
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
        return {"optimizer": optimizer, "lr_scheduler": scheduler}

class LossTracker(Callback):
    """
    PyTorch Lightning callback to track training and validation losses.
    """
    def __init__(self):
        self.train_losses = []
        self.val_losses = []

    def on_train_epoch_end(self, trainer, pl_module):
        """
        Record training loss at the end of each epoch.

        Parameters
        ----------
        trainer : pl.Trainer
            The trainer instance.
        pl_module : pl.LightningModule
            The model being trained.
        """
        self.train_losses.append(trainer.callback_metrics["train_loss"].item())

    def on_validation_epoch_end(self, trainer, pl_module):
        """
        Record validation loss at the end of each epoch.

        Parameters
        ----------
        trainer : pl.Trainer
            The trainer instance.
        pl_module : pl.LightningModule
            The model being validated.
        """
        self.val_losses.append(trainer.callback_metrics["val_loss"].item())
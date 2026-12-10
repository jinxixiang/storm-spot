"""The spot-level expression head.

Same architecture as `2_pretrain/heads.py` with the FiLM conditioning removed,
and that removal is the deliberate decision `3_finetune_visium/README.md` asks
for. Pretraining conditions its head on a dataset embedding because its 3000
output columns mean different genes in different studies, so the head has to be
told which gene space it is writing into. Here a run is ONE organ with ONE
500-gene panel, so there is exactly one gene space and nothing to condition on.

Worse than useless, in fact: the only per-sample identity available to condition
on would be the slide, and a slide embedding cannot be built for the held-out
slides the model is scored on, nor for a new WSI at inference. That is the whole
task.

The pretrained `he_head` weights are NOT reused. Its `fc2` is (3000, 1024) over
the pretraining corpus's per-study panels, whose gene vocabulary is not the one
`1_preprocess/finetune_visium` built (3145 genes, per-organ 500-gene panels), so
no row of it maps onto a column here. v1 dropped the head the same way.

The output ReLU is gone too — see `RegHead`. The head predicts in standardised
space, so its range is signed and the non-negativity of log1p CPM is enforced
once, in `STORMFinetune.denormalise`.
"""
import torch


class ResidualBlock(torch.nn.Module):
    """Residual MLP block. `FiLMResidualBlock` minus the modulation."""

    def __init__(self, in_features, out_features, dropout=0.1):
        super().__init__()
        self.linear1 = torch.nn.Linear(in_features, out_features)
        self.norm1 = torch.nn.LayerNorm(out_features)
        self.linear2 = torch.nn.Linear(out_features, out_features)
        self.norm2 = torch.nn.LayerNorm(out_features)
        self.dropout = torch.nn.Dropout(dropout)
        self.activation = torch.nn.SiLU()
        self.shortcut = torch.nn.Identity() if in_features == out_features \
            else torch.nn.Linear(in_features, out_features)

    def forward(self, x):
        residual = self.shortcut(x)
        x = self.dropout(self.activation(self.norm1(self.linear1(x))))
        x = self.norm2(self.linear2(x))
        return self.dropout(self.activation(x + residual))


class RegHead(torch.nn.Module):
    """Per-spot token (768) -> STANDARDISED expression over this organ's panel.

    There is no output activation. The head emits z = (x - mu_g) / sigma_g, which
    is signed, and `STORMFinetune.denormalise` converts it back to log1p CPM with
    the non-negativity clamp applied there.

    v1 and the first version of this stage ended in a ReLU, on the reasoning that
    log1p CPM is non-negative so clamping is free. It is not free: an output unit
    whose pre-activation is negative at every spot receives exactly zero gradient
    and is dead for the rest of training. Measured on the real encoder with a
    fresh head, 51.8% of outputs were clamped at init and 43 of 466 scored genes
    came back constant.
    """

    def __init__(self, input_dim, out_dim, hidden_size=1024, dropout=0.2,
                 block_dropout=0.3):
        super().__init__()
        self.fc1 = torch.nn.Linear(input_dim, hidden_size)
        self.norm1 = torch.nn.LayerNorm(hidden_size)
        self.activation = torch.nn.SiLU()
        self.dropout = torch.nn.Dropout(dropout)
        self.res_block = ResidualBlock(hidden_size, hidden_size, dropout=block_dropout)
        self.fc2 = torch.nn.Linear(hidden_size, out_dim)

    def forward(self, x):
        x = self.dropout(self.activation(self.norm1(self.fc1(x))))
        x = self.res_block(x)
        return self.fc2(x)


def init_head_(head):
    """Kaiming init on Linear layers, zero bias — then ZERO the output layer.

    Zeroing `fc2` makes an untrained head emit z = 0 for every gene, which
    denormalises to exactly the per-gene training mean: the mean-profile
    baseline. The model therefore STARTS at the floor every reported number has
    to clear and can only improve, and it never spends capacity relearning 500
    gene means that `gene_mu` already holds.

    No gradient reaches the trunk on the first step (dL/dinput = W^T dL/dout with
    W = 0), but dL/dW is non-zero, so W leaves zero on step one and the trunk
    trains from step two. Standard, and it costs one step.
    """
    for m in head.modules():
        if isinstance(m, torch.nn.Linear):
            torch.nn.init.kaiming_normal_(m.weight, mode='fan_in',
                                          nonlinearity='leaky_relu')
            if m.bias is not None:
                torch.nn.init.zeros_(m.bias)
    torch.nn.init.zeros_(head.fc2.weight)
    torch.nn.init.zeros_(head.fc2.bias)

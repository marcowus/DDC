"""Simple PINN example for the HDT drying model.

This script demonstrates how to import the analytical HDT model and
construct a very small physics‑informed neural network (PINN) that
approximates the coupled heat and mass transfer equations in one
spatial dimension.  The PDE system solved is a simplified version of
the balances used in the HDT model and is intended only as a starting
point for further development.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.autograd import grad

from hdt_pneumatic_dryer_improved import HDTParams


# -----------------------------------------------------------------------------
# Helper functions expressed with torch operations
# -----------------------------------------------------------------------------

def moisture_weighted_cp_torch(X: torch.Tensor, p: HDTParams) -> torch.Tensor:
    """Return specific heat as a differentiable torch operation."""
    return (p.hCp1 + X * p.hCp2) / (1.0 + X)


def latent_heat_torch(T: torch.Tensor) -> torch.Tensor:
    """Approximate latent heat of vaporisation (J/kg).

    The dependence on water activity is neglected for simplicity.
    """
    T_c = T - 273.15
    return (2501.0 - 2.361 * T_c) * 1000.0


# -----------------------------------------------------------------------------
# Neural network definition
# -----------------------------------------------------------------------------
class HDTPINN(nn.Module):
    def __init__(self, hidden=20, layers=4):
        super().__init__()
        net = []
        in_dim = 2  # x and t
        for i in range(layers - 1):
            net.append(nn.Linear(in_dim if i == 0 else hidden, hidden))
            net.append(nn.Tanh())
        net.append(nn.Linear(hidden, 2))  # outputs T and X
        self.net = nn.Sequential(*net)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        inputs = torch.cat([x, t], dim=1)
        return self.net(inputs)


# -----------------------------------------------------------------------------
# PINN training routine
# -----------------------------------------------------------------------------
def train_pinn(steps: int = 200) -> HDTPINN:
    p = HDTParams()
    model = HDTPINN()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Collocation points (x in [0,1] m, t in [0,1] s)
    n_f = 50
    xf = torch.rand(n_f, 1, requires_grad=True)
    tf = torch.rand(n_f, 1, requires_grad=True)

    for step in range(steps):
        opt.zero_grad()
        out = model(xf, tf)
        T = out[:, 0:1]
        X = out[:, 1:2]

        # First derivatives
        T_t = grad(T, tf, torch.ones_like(T), create_graph=True)[0]
        T_x = grad(T, xf, torch.ones_like(T), create_graph=True)[0]
        X_t = grad(X, tf, torch.ones_like(X), create_graph=True)[0]
        X_x = grad(X, xf, torch.ones_like(X), create_graph=True)[0]

        # Second derivatives
        T_xx = grad(T_x, xf, torch.ones_like(T_x), create_graph=True)[0]
        X_xx = grad(X_x, xf, torch.ones_like(X_x), create_graph=True)[0]

        # Physical properties
        Cp = moisture_weighted_cp_torch(X, p)
        L_v = latent_heat_torch(T)

        # Simplified PDE residuals
        rho = p.rho_tobacco
        lambda_eff = 0.5
        h = p.hHDT
        D_eff = 1e-6

        res_T = rho * Cp * T_t - lambda_eff * T_xx + h * (T - p.Tair) + L_v * X_t
        res_X = rho * X_t - D_eff * X_xx

        loss_f = (res_T**2 + res_X**2).mean()

        # Initial conditions at t=0
        x0 = torch.rand(20, 1)
        t0 = torch.zeros_like(x0)
        out0 = model(x0, t0)
        T0 = out0[:, 0:1]
        X0 = out0[:, 1:2]
        loss_ic = ((T0 - p.Tair)**2 + (X0 - 0.2)**2).mean()

        loss = loss_f + loss_ic
        loss.backward()
        opt.step()
        if step % 50 == 0:
            print(f"step {step}: loss={loss.item():.3e}")

    return model


if __name__ == "__main__":
    # Run a short training loop for demonstration
    trained_model = train_pinn(steps=100)
    # Predict centre point after 1 s
    x = torch.tensor([[0.5]])
    t = torch.tensor([[1.0]])
    T_pred, X_pred = trained_model(x, t).detach().numpy().flatten()
    print(f"Predicted T={T_pred:.2f} K, X={X_pred:.3f}")

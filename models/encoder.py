import torch
import torch.nn as nn
from models.residual import ResidualStack


class Encoder(nn.Module):
    """
    q_theta(z|x): x -> latente continuo.

    - down2d=False (FAWN, GIROS, CAEZ, Fraunhofer): reduce x4 solo en vertical (4 x 1).
    - down2d=True (5GmmGesture): reduce x2 en cada eje (2 x 2), mismo factor total x4.

    La estructura de capas es la misma en los dos casos (mismos nombres en el state_dict),
    así que los modelos ya entrenados sin down2d se siguen cargando igual.
    """

    def __init__(self, in_dim, h_dim, n_res_layers, res_h_dim, down2d=False):
        super(Encoder, self).__init__()

        if down2d:
            k1, s1, p1 = (4, 4), (2, 2), (1, 1)   # /2 en los dos ejes
            k2, s2, p2 = (3, 3), (1, 1), (1, 1)   # sin reducción
            k3, p3 = (3, 3), (1, 1)
        else:
            k1, s1, p1 = (4, 1), (2, 1), (1, 0)   # /2 en vertical
            k2, s2, p2 = (4, 1), (2, 1), (1, 0)   # /2 en vertical
            k3, p3 = (3, 1), (1, 0)

        self.conv_stack = nn.Sequential(
            nn.Conv2d(in_dim, h_dim // 2, kernel_size=k1, stride=s1, padding=p1),
            nn.ReLU(),
            nn.Conv2d(h_dim // 2, h_dim, kernel_size=k2, stride=s2, padding=p2),
            nn.ReLU(),
            nn.Conv2d(h_dim, h_dim, kernel_size=k3, stride=(1, 1), padding=p3),
            ResidualStack(h_dim, h_dim, res_h_dim, n_res_layers),
        )

    def forward(self, x):
        return self.conv_stack(x)


if __name__ == "__main__":
    x = torch.randn(4, 2, 360, 6)
    print("FAWN       :", Encoder(2, 128, 2, 32)(x).shape)               # (4, 128, 90, 6)
    x = torch.randn(4, 1, 50, 56)
    print("5GmmGesture:", Encoder(1, 128, 2, 32, down2d=True)(x).shape)  # (4, 128, 25, 28)

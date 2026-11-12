import torch
import torch.nn as nn
from models.residual import ResidualStack


class Decoder(nn.Module):
    """
    p_phi(x|z): latente cuantizado -> reconstrucción.

    - down2d=False: amplía x4 solo en vertical (simétrico del encoder normal).
    - down2d=True: amplía x2 en cada eje (simétrico del encoder 2 x 2).

    Mismas capas en los dos casos (mismos nombres en el state_dict).
    """

    def __init__(self, in_dim, h_dim, n_res_layers, res_h_dim, out_dim=2, down2d=False):
        super(Decoder, self).__init__()

        if down2d:
            k1, p1 = (3, 3), (1, 1)
            k2, s2, p2 = (3, 3), (1, 1), (1, 1)   # sin ampliación
            k3, s3, p3 = (4, 4), (2, 2), (1, 1)   # x2 en los dos ejes
        else:
            k1, p1 = (3, 1), (1, 0)
            k2, s2, p2 = (4, 1), (2, 1), (1, 0)   # x2 en vertical
            k3, s3, p3 = (4, 1), (2, 1), (1, 0)   # x2 en vertical

        self.inverse_conv_stack = nn.Sequential(
            nn.ConvTranspose2d(in_dim, h_dim, kernel_size=k1, stride=(1, 1), padding=p1),
            ResidualStack(h_dim, h_dim, res_h_dim, n_res_layers),
            nn.ConvTranspose2d(h_dim, h_dim, kernel_size=k2, stride=s2, padding=p2),
            nn.ReLU(),
            nn.ConvTranspose2d(h_dim, out_dim, kernel_size=k3, stride=s3, padding=p3),
        )

    def forward(self, x):
        return self.inverse_conv_stack(x)


if __name__ == "__main__":
    z = torch.randn(4, 64, 90, 6)
    print("FAWN       :", Decoder(64, 128, 2, 32, out_dim=2)(z).shape)               # (4, 2, 360, 6)
    z = torch.randn(4, 64, 25, 28)
    print("5GmmGesture:", Decoder(64, 128, 2, 32, out_dim=1, down2d=True)(z).shape)  # (4, 1, 50, 56)
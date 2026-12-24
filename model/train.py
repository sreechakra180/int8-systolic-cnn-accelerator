"""Train the small CNN on scikit-learn's 8x8 digits and export float weights. Needs torch and scikit-learn
(.venv-sionna has both). The exported model/float_model.npz is committed, so other checks do not need torch."""
import pathlib
import numpy as np, torch
import torch.nn as nn, torch.nn.functional as F
from sklearn.datasets import load_digits

torch.manual_seed(0)
X, y = load_digits(return_X_y=True)
X = (X / 16.0).astype(np.float32).reshape(-1, 1, 8, 8)
idx = np.random.default_rng(0).permutation(len(X))
test, train = idx[:360], idx[360:]


class Net(nn.Module):
    """conv 8@3x3 - ReLU - pool - conv 16@3x3 - ReLU - pool - fully connected 10"""
    def __init__(self):
        super().__init__()
        self.c1, self.c2, self.fc = nn.Conv2d(1, 8, 3, padding=1), nn.Conv2d(8, 16, 3, padding=1), nn.Linear(64, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), 2)
        x = F.max_pool2d(F.relu(self.c2(x)), 2)
        return self.fc(x.flatten(1))


net, xt, yt = Net(), torch.tensor(X[train]), torch.tensor(y[train])
opt = torch.optim.Adam(net.parameters(), 3e-3, weight_decay=1e-4)
for epoch in range(40):
    for b in torch.randperm(len(xt)).split(64):
        opt.zero_grad(); F.cross_entropy(net(xt[b]), yt[b]).backward(); opt.step()
acc = (net(torch.tensor(X[test])).argmax(1).numpy() == y[test]).mean()
print("float test accuracy", acc)
g = lambda t: t.detach().numpy()
np.savez_compressed(pathlib.Path(__file__).with_name("float_model.npz"),
                    w1=g(net.c1.weight), b1=g(net.c1.bias), w2=g(net.c2.weight), b2=g(net.c2.bias),
                    w3=g(net.fc.weight), b3=g(net.fc.bias), calib=X[train][:256], x_test=X[test], y_test=y[test],
                    float_acc=acc)

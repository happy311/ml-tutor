"""TabNet-style, ResNet and 1D CNN for tables. torch is imported only when used."""
import numpy as np

class Net:
    def __init__(self, kind, task, epochs, lr):
        self.kind, self.task = kind, task
        self.epochs, self.lr = int(min(max(epochs, 1), 300)), float(min(max(lr, 1e-5), 0.1))

    def module(self, n, out):
        import torch
        from torch import nn
        kind = self.kind
        class Model(nn.Module):
            def __init__(s):
                super().__init__()
                if kind == "cnn":
                    s.body = nn.Sequential(nn.Unflatten(1, (1, n)), nn.Conv1d(1, 16, 3, padding=1), nn.ReLU(),
                                           nn.Conv1d(16, 16, 3, padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(16 * n, out))
                elif kind == "resnet":
                    s.first, s.last = nn.Linear(n, 48), nn.Linear(48, out)
                    s.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(48), nn.Linear(48, 48), nn.ReLU(), nn.Linear(48, 48)) for _ in range(3)])
                else:
                    s.masks = nn.ModuleList([nn.Linear(n, n) for _ in range(3)])
                    s.steps = nn.ModuleList([nn.Sequential(nn.Linear(n, 32), nn.ReLU()) for _ in range(3)])
                    s.last = nn.Linear(32, out)
            def forward(s, x):
                if kind == "cnn": return s.body(x)
                if kind == "resnet":
                    h = s.first(x)
                    for b in s.blocks: h = h + b(h)
                    return s.last(h)
                prior, total, s.used = torch.ones_like(x), 0, 0
                for mask, step in zip(s.masks, s.steps):
                    m = torch.softmax(mask(x) + torch.log(prior + 1e-6), 1)
                    prior = prior * (1.3 - m)
                    total = total + step(m * x)
                    s.used = s.used + m.detach().mean(0) / 3
                return s.last(total)
        return Model()

    def fit(self, X, y):
        import torch
        torch.manual_seed(0)
        X, y = torch.tensor(np.asarray(X), dtype=torch.float32), np.asarray(y)
        if self.task == "classification":
            self.classes_, ids = np.unique(y, return_inverse=True)
            target, out, cost = torch.tensor(ids), len(self.classes_), torch.nn.functional.cross_entropy
        else:
            self.mean, self.std = float(y.mean()), float(y.std() or 1)
            target = torch.tensor((y.astype(float) - self.mean) / self.std, dtype=torch.float32)[:, None]
            out, cost = 1, torch.nn.functional.mse_loss
        self.net = self.module(X.shape[1], out)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        self.losses = []
        for _ in range(self.epochs):
            total = 0.0
            for b in torch.randperm(len(X)).split(64):
                opt.zero_grad()
                loss = cost(self.net(X[b]), target[b])
                loss.backward()
                opt.step()
                total += loss.item() * len(b)
            self.losses.append(total / len(X))
        return self

    def raw(self, X):
        import torch
        self.net.eval()
        with torch.no_grad():
            return self.net(torch.tensor(np.asarray(X), dtype=torch.float32))

    def predict(self, X):
        out = self.raw(X)
        if self.task == "classification": return self.classes_[out.argmax(1).numpy()]
        return out[:, 0].numpy() * self.std + self.mean

    def __getattr__(self, name):
        if name == "predict_proba" and self.__dict__.get("task") == "classification":
            return lambda X: self.raw(X).softmax(1).numpy()
        raise AttributeError(name)

    def score(self, X, y):
        p, y = self.predict(X), np.asarray(y)
        if self.task == "classification": return float((p == y).mean())
        y = y.astype(float)
        return float(1 - ((y - p) ** 2).sum() / (((y - y.mean()) ** 2).sum() or 1))

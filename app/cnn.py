"""A small convolutional network. torch is imported only when this is used."""
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import train_test_split

def tensor(X, size):
    return torch.tensor(X.reshape(-1, size, size, 3).transpose(0, 3, 1, 2).copy(), dtype=torch.float32)

def block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2))

class CNN:
    def __init__(self, size):
        self.size = size

    def fit(self, X, y, log, chart, series, epochs=25):
        torch.manual_seed(0)
        self.classes_ = np.unique(y)
        ids = np.searchsorted(self.classes_, y)
        Xa, Xv, a, v = train_test_split(X, ids, test_size=max(len(self.classes_), int(len(ids) * 0.15)), stratify=ids, random_state=0)
        Xa, Xv, a = tensor(Xa, self.size), tensor(Xv, self.size), torch.tensor(a)
        self.net = nn.Sequential(block(3, 16), block(16, 32), block(32, 64), nn.Flatten(), nn.Dropout(0.3),
                                 nn.Linear(64 * (self.size // 8) ** 2, len(self.classes_)))
        opt = torch.optim.Adam(self.net.parameters(), lr=0.001)
        losses, scores = [], []
        log("CNN layers", "Three blocks of filters (16, 32, 64). Each finds patterns, then halves the image. The last layer picks a class. Adam trains it.")
        for _ in range(epochs):
            self.net.train()
            total = 0.0
            for batch in torch.randperm(len(a)).split(32):
                if len(batch) < 2: continue
                x = Xa[batch]
                flip = torch.rand(len(batch)) < 0.5
                x = torch.where(flip[:, None, None, None], x.flip(3), x)
                opt.zero_grad()
                loss = nn.functional.cross_entropy(self.net(x), a[batch])
                loss.backward()
                opt.step()
                total += loss.item() * len(batch)
            self.net.eval()
            with torch.no_grad():
                scores.append(float((self.net(Xv).argmax(1).numpy() == v).mean()))
            losses.append(total / len(a))
        steps = range(1, epochs + 1)
        log("Training loss", "Lower means the network fits the training images better. Images are randomly mirrored to add variety.",
            chart("epoch", "loss", [series("loss", steps, losses)]))
        log("Validation accuracy", "Measured on training-set images the network did not learn from.",
            chart("epoch", "accuracy", [series("validation", steps, scores)]))
        return self

    def predict_proba(self, X):
        self.net.eval()
        with torch.no_grad():
            return torch.softmax(self.net(tensor(np.asarray(X, dtype=np.float32), self.size)), 1).numpy()

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]

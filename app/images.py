"""Image classification from a ZIP with one subfolder per class. Nothing is written to disk."""
import base64, io, zipfile
from pathlib import PurePosixPath
import numpy as np
from PIL import Image, ImageOps
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC

Image.MAX_IMAGE_PIXELS = 25_000_000
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif"}

def open_image(data):
    return ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")

def fit_size(img, size, mode):
    if mode == "crop": return ImageOps.fit(img, (size, size))
    return ImageOps.pad(img, (size, size), color=(0, 0, 0))

def vector(img):
    return np.asarray(img, dtype=np.float32).ravel() / 255

def uri(img):
    out = io.BytesIO()
    img.save(out, "PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()

def train(data, mode, log, kind="cnn"):
    z = zipfile.ZipFile(io.BytesIO(data))
    files = [i for i in z.infolist() if not i.is_dir() and PurePosixPath(i.filename).suffix.lower() in EXT
             and len(PurePosixPath(i.filename).parts) > 1 and "__MACOSX" not in i.filename
             and not PurePosixPath(i.filename).name.startswith(".")]
    if len(files) > 2000 or sum(i.file_size for i in files) > 200 * 1024 * 1024:
        raise ValueError("Use at most 2000 images and 200 MB unzipped.")
    images, labels, dims, bad = [], [], [], 0
    for i in files:
        try:
            img = open_image(z.read(i))
        except Exception:
            bad += 1
            continue
        dims.append(img.size)
        img.thumbnail((256, 256))
        images.append(img)
        labels.append(PurePosixPath(i.filename).parts[-2])
    names, counts = np.unique(labels, return_counts=True)
    if len(names) < 2 or counts.min() < 5:
        raise ValueError("Need at least 2 class folders with 5 or more readable images each.")
    log("Images per class", f"{len(images)} images read, {bad} unreadable ones skipped.", {str(n): int(c) for n, c in zip(names, counts)})
    w, h = np.array(dims).T
    log("Original dimensions", "Images must all be the same size before a model can use them.",
        {"table": {f"{k} (width x height)": f"{int(f(w))} x {int(f(h))}" for k, f in [("Smallest", np.min), ("Middle", np.median), ("Largest", np.max)]}})
    size = 64 if np.median(np.minimum(w, h)) >= 64 else 32
    fixed = [fit_size(i, size, mode) for i in images]
    how = "cut the longer side from both ends" if mode == "crop" else "added black bars to the shorter side"
    log("Resize", f"Turned to RGB and made {size} x {size}: we {how}, keeping the shape undistorted.",
        {"images": [{"src": uri(o), "label": l + " before"} for o, l in zip(images[:3], labels)] +
                   [{"src": uri(o), "label": l + " after"} for o, l in zip(fixed[:3], labels)]})
    X = np.array([vector(i) for i in fixed])
    Xtr, Xte, ytr, yte = train_test_split(X, np.array(labels), test_size=0.2, stratify=labels, random_state=0)
    if kind == "cnn":
        from .cnn import CNN
        from .compare import chart, series
        log("Prepare pixels", f"The CNN keeps each image as a {size} x {size} grid with 3 colours. {len(Xtr)} train, {len(Xte)} test.")
        model = CNN(size).fit(Xtr, ytr, log, chart, series)
    else:
        log("Prepare pixels", f"Each image becomes {X.shape[1]} numbers from 0 to 1. PCA then compresses them. {len(Xtr)} train, {len(Xte)} test.")
        k = min(80, int(len(Xtr) * 0.6))
        options = {"Logistic regression": LogisticRegression(max_iter=2000), "SVM": SVC(probability=True, random_state=0),
                   "Random forest": RandomForestClassifier(random_state=0), "Neural network": MLPClassifier(max_iter=500, random_state=0)}
        models = {n: make_pipeline(PCA(k, whiten=True, random_state=0), m) for n, m in options.items()}
        scores = {n: float(cross_val_score(m, Xtr, ytr, cv=3).mean()) for n, m in models.items()}
        best = max(scores, key=scores.get)
        log("Compare models", f"Cross-validation on training images. Best: {best}.", scores)
        model = models[best].fit(Xtr, ytr)
    pred = model.predict(Xte)
    log("Test result", f"Accuracy on unseen images: {(pred == yte).mean():.3f}. Small datasets give modest results on complex photos.")
    for n in names:
        got, c = np.unique(pred[yte == n], return_counts=True)
        log(f"Test images of {n}", "What they were predicted as.", {str(g): int(v) for g, v in zip(got, c)})

    def run(data):
        img = fit_size(open_image(data), size, mode)
        p = model.predict_proba([vector(img)])[0]
        return {"prediction": str(model.classes_[p.argmax()]), "chances": {str(c): round(float(v), 3) for c, v in zip(model.classes_, p)}}
    return {"run": run}

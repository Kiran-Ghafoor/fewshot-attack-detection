import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score

KNOWN   = ["BENIGN", "DoS Hulk", "PortScan", "FTP-Patator", "SSH-Patator"]
UNKNOWN = ["DDoS", "DoS GoldenEye", "Bot"]
CAP = 10000
DROP = ["Label", "Destination Port"]
#Note:"df is the cleaned CIC-IDS2017 DataFrame created in the notebook."
def prepare(seed):
    parts = []
    for c in KNOWN + UNKNOWN:
        d = df[df.Label == c]
        parts.append(d.sample(min(len(d), CAP), random_state=seed))
    data = pd.concat(parts)
    feats = [c for c in data.columns if c not in DROP]

    known = data[data.Label.isin(KNOWN)]
    unk   = data[data.Label.isin(UNKNOWN)]
    Xk = known[feats].values.astype("float32")
    yk = known.Label.map({c: i for i, c in enumerate(KNOWN)}).values

    Xtr, Xtmp, ytr, ytmp = train_test_split(Xk, yk, test_size=0.4, stratify=yk, random_state=seed)
    Xva, Xte, yva, yte   = train_test_split(Xtmp, ytmp, test_size=0.5, stratify=ytmp, random_state=seed)

    lo, hi = np.percentile(Xtr, 1, axis=0), np.percentile(Xtr, 99, axis=0)
    sc = StandardScaler().fit(np.clip(Xtr, lo, hi))
    f = lambda X: sc.transform(np.clip(X, lo, hi)).astype("float32")

    return f(Xtr), ytr, f(Xva), yva, f(Xte), yte, f(unk[feats].values.astype("float32"))

class Encoder(nn.Module):
    def __init__(self, d_in, d_out=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, d_out))
    def forward(self, x): return self.net(x)

def train_proto(Xtr, ytr, k, episodes=500, q=15, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    enc = Encoder(Xtr.shape[1])
    opt = torch.optim.Adam(enc.parameters(), lr=1e-3)
    X = torch.tensor(Xtr)
    classes = np.unique(ytr)
    idx = {c: np.where(ytr == c)[0] for c in classes}
    enc.train()
    for ep in range(episodes):
        sup, qry, qy = [], [], []
        for c in classes:
            pick = rng.choice(idx[c], k + q, replace=False)
            sup.append(X[pick[:k]])
            qry.append(X[pick[k:]])
            qy += [int(c)] * q
        sup = torch.stack(sup)
        protos = enc(sup.view(-1, sup.shape[-1])).view(len(classes), k, -1).mean(1)
        z = enc(torch.cat(qry))
        loss = F.cross_entropy(-torch.cdist(z, protos) ** 2, torch.tensor(qy))
        opt.zero_grad(); loss.backward(); opt.step()
    return enc

@torch.no_grad()
def embed(enc, X):
    enc.eval()
    return enc(torch.tensor(X))

def nearest(enc, P, X):
    d = torch.cdist(embed(enc, X), P)
    mn, pred = d.min(1)
    return mn.numpy(), pred.numpy()

def experiment(seed, k):
    Xtr, ytr, Xva, yva, Xte, yte, Xun = prepare(seed)
    rng = np.random.default_rng(seed)

    sup_idx = np.concatenate([rng.choice(np.where(ytr == c)[0], k, replace=False) for c in np.unique(ytr)])
    results = []

    enc = train_proto(Xtr, ytr, k, seed=seed)
    P = torch.stack([embed(enc, Xtr[sup_idx[ytr[sup_idx] == c]]).mean(0) for c in np.unique(ytr)])
    dva, _   = nearest(enc, P, Xva)
    tau = np.percentile(dva, 95)
    dte, pte = nearest(enc, P, Xte)
    dun, _   = nearest(enc, P, Xun)
    results.append(dict(method="ProtoNet + rejection", seed=seed, k=k,
        macro_f1=f1_score(yte, pte, average="macro"),
        bal_acc=balanced_accuracy_score(yte, pte),
        auroc=roc_auc_score(np.r_[np.zeros(len(dte)), np.ones(len(dun))], np.r_[dte, dun]),
        frr=(dte > tau).mean(), far=(dun <= tau).mean()))

    for name, ids in [("RF few-shot", sup_idx), ("RF full data", np.arange(len(ytr)))]:
        rf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1).fit(Xtr[ids], ytr[ids])
        conf_va = rf.predict_proba(Xva).max(1)
        t = np.percentile(conf_va, 5)
        conf_te, conf_un = rf.predict_proba(Xte).max(1), rf.predict_proba(Xun).max(1)
        results.append(dict(method=name, seed=seed, k=k,
            macro_f1=f1_score(yte, rf.predict(Xte), average="macro"),
            bal_acc=balanced_accuracy_score(yte, rf.predict(Xte)),
            auroc=roc_auc_score(np.r_[np.zeros(len(conf_te)), np.ones(len(conf_un))],
                                np.r_[1 - conf_te, 1 - conf_un]),
            frr=(conf_te < t).mean(), far=(conf_un >= t).mean()))
    return results

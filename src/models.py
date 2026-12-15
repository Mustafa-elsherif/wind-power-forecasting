import numpy as np


class Persistence:
    def predict(self, tab):
        return tab["p0"].values


class Ridge:
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        self.mean = X.mean(0)
        self.std = X.std(0) + 1e-9
        Z = (X - self.mean) / self.std
        Z = np.hstack([np.ones((len(Z), 1)), Z])
        I = np.eye(Z.shape[1])
        I[0, 0] = 0
        self.w = np.linalg.solve(Z.T @ Z + self.alpha * I, Z.T @ y)
        return self

    def predict(self, X):
        Z = (X - self.mean) / self.std
        return self.w[0] + Z @ self.w[1:]


class GradientBoosting:
    def __init__(self, n_trees=200, depth=3, lr=0.1, bins=32, min_leaf=50):
        self.n_trees = n_trees
        self.depth = depth
        self.lr = lr
        self.bins = bins
        self.min_leaf = min_leaf

    def to_bins(self, X):
        B = np.zeros(X.shape, dtype=np.int64)
        for j in range(X.shape[1]):
            B[:, j] = np.searchsorted(self.edges[j], X[:, j], side="right")
        return B

    def best_split(self, B, r, idx):
        best = (0, None, None)
        n = len(idx)
        total = r[idx].sum()
        for j in range(B.shape[1]):
            b = B[idx, j]
            s = np.bincount(b, weights=r[idx], minlength=self.bins)
            c = np.bincount(b, minlength=self.bins)
            sl = np.cumsum(s)[:-1]
            cl = np.cumsum(c)[:-1]
            cr = n - cl
            ok = (cl >= self.min_leaf) & (cr >= self.min_leaf)
            if not ok.any():
                continue
            gain = np.where(ok, sl**2 / np.maximum(cl, 1) + (total - sl)**2 / np.maximum(cr, 1), -np.inf)
            k = int(np.argmax(gain))
            g = gain[k] - total**2 / n
            if g > best[0]:
                best = (g, j, k)
        return best[1], best[2]

    def build_tree(self, B, r):
        nodes = []
        leaves = [(0, np.arange(len(r)))]
        tree = {}
        for level in range(self.depth):
            new = []
            for node, idx in leaves:
                j, k = self.best_split(B, r, idx)
                if j is None:
                    tree[node] = ("leaf", r[idx].mean() * self.lr)
                    continue
                tree[node] = ("split", j, k)
                go_left = B[idx, j] <= k
                new.append((2 * node + 1, idx[go_left]))
                new.append((2 * node + 2, idx[~go_left]))
            leaves = new
        for node, idx in leaves:
            tree[node] = ("leaf", r[idx].mean() * self.lr)
        return tree

    def tree_predict(self, tree, B):
        out = np.zeros(len(B))
        node = np.zeros(len(B), dtype=int)
        for _ in range(self.depth + 1):
            for n in np.unique(node[node >= 0]):
                rows = node == n
                t = tree[n]
                if t[0] == "leaf":
                    out[rows] = t[1]
                    node[rows] = -1
                else:
                    left = B[rows, t[1]] <= t[2]
                    node[rows] = np.where(left, 2 * n + 1, 2 * n + 2)
            if (node == -1).all():
                break
        return out

    def fit(self, X, y):
        qs = np.linspace(0, 1, self.bins + 1)[1:-1]
        self.edges = [np.unique(np.quantile(X[:, j], qs)) for j in range(X.shape[1])]
        B = self.to_bins(X)
        self.base = y.mean()
        pred = np.full(len(y), self.base)
        self.trees = []
        for _ in range(self.n_trees):
            tree = self.build_tree(B, y - pred)
            pred += self.tree_predict(tree, B)
            self.trees.append(tree)
        return self

    def predict(self, X):
        B = self.to_bins(X)
        pred = np.full(len(X), self.base)
        for tree in self.trees:
            pred += self.tree_predict(tree, B)
        return pred

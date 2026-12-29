"""The three models, written in NumPy alone."""

import numpy as np


class Persistence:
    """The power stays as it is now."""

    def predict(self, tab):
        return tab["p0"].values


class Ridge:
    """Linear regression on standardised inputs with a penalty on large weights."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        self.mean = X.mean(0)
        self.std = X.std(0) + 1e-9
        Z = np.hstack([np.ones((len(X), 1)), (X - self.mean) / self.std])
        penalty = self.alpha * np.eye(Z.shape[1])
        penalty[0, 0] = 0  # the intercept is not penalised
        self.w = np.linalg.solve(Z.T @ Z + penalty, Z.T @ y)
        return self

    def predict(self, X):
        return self.w[0] + (X - self.mean) / self.std @ self.w[1:]


class GradientBoosting:
    """Squared-error boosting of shallow trees over binned inputs.

    A tree is a dictionary from node number to ("split", input, bin) or ("leaf", value).
    The children of node n are 2n + 1, for bins up to the split, and 2n + 2.
    """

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
        """The input and bin that reduce the squared error of r the most."""
        best = (0, None, None)
        n = len(idx)
        total = r[idx].sum()
        for j in range(B.shape[1]):
            b = B[idx, j]
            sums = np.bincount(b, weights=r[idx], minlength=self.bins)
            counts = np.bincount(b, minlength=self.bins)
            left_sum = np.cumsum(sums)[:-1]
            left_n = np.cumsum(counts)[:-1]
            right_n = n - left_n
            ok = (left_n >= self.min_leaf) & (right_n >= self.min_leaf)
            if not ok.any():
                continue
            score = left_sum**2 / np.maximum(left_n, 1) + (total - left_sum) ** 2 / np.maximum(right_n, 1)
            score = np.where(ok, score, -np.inf)
            k = int(np.argmax(score))
            gain = score[k] - total**2 / n
            if gain > best[0]:
                best = (gain, j, k)
        return best[1], best[2]

    def build_tree(self, B, r):
        tree = {}
        open_nodes = [(0, np.arange(len(r)))]
        for _ in range(self.depth):
            children = []
            for node, idx in open_nodes:
                j, k = self.best_split(B, r, idx)
                if j is None:
                    tree[node] = ("leaf", r[idx].mean() * self.lr)
                    continue
                tree[node] = ("split", j, k)
                left = B[idx, j] <= k
                children.append((2 * node + 1, idx[left]))
                children.append((2 * node + 2, idx[~left]))
            open_nodes = children
        for node, idx in open_nodes:
            tree[node] = ("leaf", r[idx].mean() * self.lr)
        return tree

    @staticmethod
    def tree_predict(tree, B):
        out = np.zeros(len(B))
        waiting = {0: np.arange(len(B))}
        while waiting:
            node, rows = waiting.popitem()
            t = tree[node]
            if t[0] == "leaf":
                out[rows] = t[1]
                continue
            left = B[rows, t[1]] <= t[2]
            waiting[2 * node + 1] = rows[left]
            waiting[2 * node + 2] = rows[~left]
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

    def to_dict(self):
        """Plain numbers, for a JSON file that Python and the web page both read."""
        trees = [
            {str(n): [float(t[1])] if t[0] == "leaf" else [int(t[1]), int(t[2])] for n, t in tree.items()}
            for tree in self.trees
        ]
        return {"base": float(self.base), "edges": [e.tolist() for e in self.edges], "trees": trees}

    @classmethod
    def from_dict(cls, d):
        model = cls(n_trees=len(d["trees"]))
        model.base = d["base"]
        model.edges = [np.array(e) for e in d["edges"]]
        model.trees = [
            {int(n): ("leaf", t[0]) if len(t) == 1 else ("split", t[0], t[1]) for n, t in tree.items()}
            for tree in d["trees"]
        ]
        return model

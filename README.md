# ml-from-scratch
[![tests](https://github.com/shohamchakraborty/ml-from-scratch/actions/workflows/tests.yml/badge.svg)](https://github.com/shohamchakraborty/ml-from-scratch/actions/workflows/tests.yml)
Five classic machine learning algorithms implemented from scratch in pure NumPy, with a
scikit-learn-style API (`fit` / `predict` / `score`). Every algorithm is tested against
scikit-learn on the same data: predictions, coefficients or tree structure must match.

| Algorithm | File | What's implemented |
|---|---|---|
| **KMeans** | [`kmeans.py`](mlscratch/kmeans.py) | Lloyd's algorithm, random and k-means++ initialisation, `n_init` restarts, `inertia_`, empty-cluster handling |
| **LinearRegression** | [`linear_regression.py`](mlscratch/linear_regression.py) | Closed form (least squares via `lstsq`) and gradient descent with `loss_history_` and divergence detection |
| **LogisticRegression** | [`logistic_regression.py`](mlscratch/logistic_regression.py) | Binary, gradient descent on log loss, overflow-free sigmoid, `predict_proba`, `loss_history_`, custom threshold |
| **KNNClassifier** | [`knn.py`](mlscratch/knn.py) | Fully vectorised Euclidean distances (no loop over training points), majority vote, `kneighbors`, `predict_proba` |
| **DecisionTreeClassifier** | [`decision_tree.py`](mlscratch/decision_tree.py) | CART with Gini impurity, `max_depth`, `min_samples_split`, recursive tree of `Node`s |

Only NumPy is used inside the package. scikit-learn appears only in the tests and the demo
notebook, as the reference.

## Results

From [`notebooks/demo.ipynb`](notebooks/demo.ipynb), on held-out test sets:

| Algorithm | Metric | mlscratch | scikit-learn |
|---|---|---|---|
| KMeans | inertia (3 blobs) | 1014.0266 | 1014.0266 |
| LinearRegression (closed form) | test R² | 0.9934 | 0.9934 |
| LogisticRegression | test accuracy | 0.9467 | 0.9467 |
| KNNClassifier (k = 15) | test accuracy | 0.8300 | 0.8300 |
| DecisionTreeClassifier (depth 4) | test accuracy | 0.9500 | 0.9500 |

### KMeans: clusters and the elbow method
![KMeans clusters and elbow plot](docs/images/kmeans.png)

### LinearRegression: closed form vs gradient descent, and the learning rate
![Linear regression fit and loss curves](docs/images/linear_regression.png)

### LogisticRegression: probability map, decision boundary, training loss
![Logistic regression decision boundary and loss](docs/images/logistic_regression.png)

### KNN: how k trades variance for bias
![KNN decision boundaries for k = 1 and k = 15](docs/images/knn.png)

### Decision tree: depth and overfitting
![Decision tree regions at different depths](docs/images/decision_tree.png)

## Install

Requires Python 3.10+.

```bash
git clone <this repo>
cd ml-from-scratch
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -e ".[dev]"         # the package + pytest, scikit-learn, matplotlib, jupyter
```

## Usage

```python
from sklearn.datasets import load_iris
from mlscratch import DecisionTreeClassifier, KNNClassifier, train_test_split

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)

tree = DecisionTreeClassifier(max_depth=3).fit(X_train, y_train)
print(f"tree accuracy: {tree.score(X_test, y_test):.3f}")   # tree accuracy: 0.978

knn = KNNClassifier(n_neighbors=5).fit(X_train, y_train)
print(knn.predict_proba(X_test[:3]))   # one row per sample, one column per class
```

Every model follows the same conventions as scikit-learn: settings go in the constructor,
`fit()` returns `self`, and learned attributes end in an underscore (`coef_`,
`cluster_centers_`, `tree_`). Bad input fails early with a clear message: calling `predict`
before `fit` raises `NotFittedError`, and wrong shapes raise `ValueError`.

## Tests

```bash
pytest -v
```

184 tests, run by GitHub Actions on every push (Python 3.10 and 3.13). For each algorithm they cover:

- **Core maths on hand-computed examples**: e.g. the gradient of the MSE at a point worked out on paper.
- **Independent checks**: gradients against a finite-difference estimate; distances against a slow loop.
- **Numerical edge cases**: `sigmoid(-1000)` without overflow, no `nan` distances, empty clusters, duplicated features.
- **scikit-learn comparison**: same data in, matching output out.
- **API and validation**: `NotFittedError`, wrong shapes, invalid parameters.

## Project structure

```
mlscratch/
    base.py                 input validation, NotFittedError
    utils.py                train_test_split, accuracy_score, mean_squared_error, r2_score
    kmeans.py
    linear_regression.py
    logistic_regression.py
    knn.py
    decision_tree.py
tests/                      one test file per module
notebooks/demo.ipynb        one section per algorithm, with plots
docs/images/                plots used in this README (saved by the notebook)
.github/workflows/tests.yml CI: pytest on every push
```

## Implementation notes

Details that took more care than the textbook formula:

- **Least squares without `inv`.** The closed form uses `np.linalg.lstsq` instead of
  `inv(XᵀX) @ Xᵀy`. When features are collinear, `XᵀX` is singular; `lstsq` (via SVD) still
  returns the minimum-norm solution. A test with a duplicated feature fails for `inv` and `solve`.
- **Overflow-free sigmoid.** `1 / (1 + exp(-z))` overflows for z = −1000. The implementation uses
  `exp(-|z|)`, which is always in (0, 1], with a separate formula for each sign of z.
- **Log loss without `log(0)`.** The loss is computed as `logaddexp(0, z) − y·z`, which is
  algebraically equal to binary cross-entropy but stays finite when p rounds to exactly 0 or 1.
- **Distances without a 3D array.** KNN uses ‖a − b‖² = ‖a‖² − 2a·b + ‖b‖², which is one matrix
  multiplication instead of an `(n_queries, n_train, n_features)` array. Rounding can make a
  distance slightly negative, so it is clamped at 0 before the square root. A test checks
  peak memory.
- **Empty clusters.** If no point is assigned to a centroid, k-means keeps the old centroid instead
  of taking the mean of nothing.
- **Tree ties.** When two splits are exactly equally good, this tree takes the first feature,
  while scikit-learn picks at random. Trees that never hit a tie match scikit-learn split for split.
  Fully grown trees match in depth, leaf count and training fit, but can differ on new points.

## Limitations

Written to be read and understood, not to be fast:

- LogisticRegression is binary only, and neither regression model has regularisation.
- KNN computes all distances by brute force (no KD-tree or ball tree) and keeps the full
  `n_queries × n_train` matrix in memory.
- The tree's split search is O(n²) per feature per node. Sorting once and updating class
  counts incrementally would make it O(n log n).
- Tree prediction walks the tree in a Python loop, one sample at a time.

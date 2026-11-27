"""mlscratch: classic machine learning algorithms in pure NumPy.

Everything a user needs is importable from the top level, e.g.
    from mlscratch import train_test_split, accuracy_score
"""

from mlscratch.base import NotFittedError
from mlscratch.decision_tree import DecisionTreeClassifier
from mlscratch.kmeans import KMeans
from mlscratch.knn import KNNClassifier
from mlscratch.linear_regression import LinearRegression
from mlscratch.logistic_regression import LogisticRegression
from mlscratch.utils import accuracy_score, mean_squared_error, r2_score, train_test_split

__version__ = "0.1.0"

# __all__ lists the public names. `from mlscratch import *` imports exactly these.
__all__ = [
    "DecisionTreeClassifier",
    "KMeans",
    "KNNClassifier",
    "LinearRegression",
    "LogisticRegression",
    "NotFittedError",
    "accuracy_score",
    "mean_squared_error",
    "r2_score",
    "train_test_split",
]

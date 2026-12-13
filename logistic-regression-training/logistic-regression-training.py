import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    X=np.asarray(X)
    y= np.asarray(y)
    N,D=X.shape
    w=np.zeros(D)
    b=0
    for step in range(steps):
        Z=X@w+b
        Probabilities=_sigmoid(Z)
        gra_w= X.T@(Probabilities-y)/N
        gra_b=np.mean(Probabilities-y)
        w-=lr*gra_w
        b-=lr*gra_b
    return w,b
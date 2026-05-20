import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import convolution_matrix

def soft(v, T):
    return np.sign(v) * np.maximum(np.abs(v) - T, 0)

def ista(y, H, lambda_param, alpha, Nit):
    """
    x, J = ista(y, H, lambda_param, alpha, Nit)

    L1-regularized signal restoration using the iterated
    soft-thresholding algorithm (ISTA)
    Minimizes J(x) = ||y - H*x||^2 + lambda*||x||
    
    INPUT
    y            - observed signal
    H            - matrix/operator
    lambda_param - regularization parameter
    alpha        - need alpha >= max(eig(H.T @ H))
    Nit          - number of iterations
    
    OUTPUT
    x            - result of deconvolution
    J            - objective function
    """

    J = np.zeros(Nit)       # Objective function
    x = 0 * (H.T @ y)       # Initialize x
    T = lambda_param / (2 * alpha)

    for k in range(Nit):
        Hx = H @ x
        J[k] = np.sum(np.abs(Hx.ravel() - y.ravel()) ** 2) + lambda_param * np.sum(np.abs(x.ravel()))
        x = soft(x + (H.T @ (y - Hx)) / alpha, T)
    
    return x, J

if __name__ == "__main__":
    # Setup filter
    h = np.array([1, 2, 3, 4, 3, 2, 1]) / 16
    N = 100
    H = convolution_matrix(h, N, mode='full')

    # Creating sparse signal
    x_true = np.zeros(N)
    x_true[7] = 1.25
    x_true[27] = 1.18
    x_true[32] = 1.55
    x_true[68] = 1.88
    x_true[88] = 1.20

    # Creating observed signal (setting random seed for reproducability)
    np.random.seed(42) # Keeps the noise identical every time you run it
    noise = np.random.normal(0, 0.03, H.shape[0]) 
    y = (H @ x_true) + noise

    # Implementing ISTA
    lambda_param = 0.1
    alpha = 1.5
    Nit = 500

    x, J = ista(y, H, lambda_param, alpha, Nit)
    
    # Visualizing
    plt.figure(figsize=(10, 8))

    plt.subplot(3, 1, 1)
    plt.stem(x_true, linefmt='k-', markerfmt='ko', basefmt='k-')
    plt.title("SPARSE SIGNAL")
    plt.xlim(0, 100)
    plt.ylim(0, 2.2)

    plt.subplot(3, 1, 2)
    plt.stem(y, linefmt='k-', markerfmt='ko', basefmt='k-')
    plt.title("OBSERVED SIGNAL")
    plt.xlim(0, 120)
    plt.ylim(-0.12, 0.55)

    plt.subplot(3, 1, 3)
    plt.stem(x, linefmt='k-', markerfmt='ko', basefmt='k-')
    plt.title("RESTORED SIGNAL")
    plt.xlim(0, 100)
    plt.ylim(0, 2.2)

    plt.tight_layout()
    plt.show()

    # Visualizing
    plt.figure(figsize=(10, 8))

    plt.plot(J)
    plt.title("OBJECTIVE FUNCTION")
    plt.xlim(0, 500)
    plt.ylim(0.68, 0.8)
    plt.show()
import numpy as np
import matplotlib.pyplot as plt

def soft(v, T):
    return np.sign(v) * np.maximum(np.abs(v) - T, 0)

def convt(h, g):
    """
    f = convt(h,g)
    Transpose convolution: f = H' @ g
    """
    Nh = len(h)
    Ng = len(g)
    f = np.convolve(h[::-1], g)
    f = f[Nh - 1 : Ng]
    return f

def ista_fns(y, H_func, Ht_func, lambda_param, alpha, Nit):
    """
    x, J =  ista_fns(y, H, lambda, alpha, Nit)
    
    L1-regularized signal restoration using the iterated
    soft-thresholding algorithm (ISTA)
    Minimizes J(x) = norm2(y-H*x)^2 + lambda*norm1(x)

    INPUT:
    y            - observed signal
    H_func       - function handle
    Ht_func      - function handle for H'
    lambda_param - regularization parameter
    alpha        - need alpha >= max(eig(H’*H))
    Nit          - number of iterations

    OUTPUT
    x            - result of deconvolution
    J            - objective function
    """
    J = np.zeros(Nit)       # Objective function
    x = 0 * Ht_func(y)      # Initialize x
    T = lambda_param / (2 * alpha)
    
    for k in range(Nit):
        Hx = H_func(x)
        J[k] = np.sum(np.abs(Hx.ravel() - y.ravel()) ** 2) + lambda_param * np.sum(np.abs(x.ravel()))
        x = soft(x + (Ht_func(y - Hx)) / alpha, T)
        
    return x, J

if __name__ == "__main__":
    # Setup filter
    h = np.array([1, 2, 3, 4, 3, 2, 1]) / 16
    N = 100

    H_func = lambda x: np.convolve(h, x)
    Ht_func = lambda g: convt(h, g)

    # Creating sparse signal
    x_true = np.zeros(N)
    x_true[7] = 1.25
    x_true[27] = 1.18
    x_true[32] = 1.55
    x_true[68] = 1.88
    x_true[88] = 1.20

    # Creating observed signal (setting random seed for reproducability)
    y_clean = H_func(x_true)
    np.random.seed(42) # Keeps the noise identical every time you run it
    noise = np.random.normal(0, 0.03, len(y_clean)) 
    y = y_clean + noise

    # Implementing ISTA
    lambda_param = 0.1
    alpha = 1.5
    Nit = 500

    x, J = ista_fns(y, H_func, Ht_func, lambda_param, alpha, Nit)
    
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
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

def _lambda_from_noise(noise_std, signal_dim):
    return float(noise_std) * np.sqrt(2.0 * np.log(max(2, signal_dim)))


def ista_fns(y, H_func, Ht_func, lambda_param, alpha, Nit, tol=1e-5, noise_std=None, return_iters=False):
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
    Nit          - maximum number of iterations
    tol          - stopping tolerance on the max absolute change in x
    noise_std    - optional noise standard deviation used to derive lambda_param
    return_iters - if True, also return the number of iterations executed

    OUTPUT
    x            - result of deconvolution
    J            - objective function
    """
    J = np.zeros(Nit)       # Objective function history up to Nit
    x = 0 * Ht_func(y)      # Initialize x
    if lambda_param is None:
        if noise_std is None:
            raise ValueError("Either lambda_param or noise_std must be provided.")
        lambda_param = _lambda_from_noise(noise_std, x.size)
    T = lambda_param / (2 * alpha)
    
    for k in range(Nit):
        x_prev = x.copy()
        Hx = H_func(x)
        J[k] = np.sum(np.abs(Hx.ravel() - y.ravel()) ** 2) + lambda_param * np.sum(np.abs(x.ravel()))
        x = soft(x + (Ht_func(y - Hx)) / alpha, T)

        if np.max(np.abs(x - x_prev)) < tol:
            J = J[: k + 1]
            break

    if return_iters:
        return x, J, len(J)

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
    noise_std = 0.03
    alpha = 1.5
    Nit = 5000

    tol = 1e-5
    x, J, n_iter = ista_fns(y, H_func, Ht_func, None, alpha, Nit, tol=tol, noise_std=noise_std, return_iters=True)
    lambda_used = _lambda_from_noise(noise_std, N)
    print(f"ISTA used lambda={lambda_used:.6f} from noise_std={noise_std} and stopped after {n_iter} iterations (cap was {Nit}, tol was {tol}).")
    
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
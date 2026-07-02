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


def cod_fns(y, h, H_func, Ht_func, lambda_param, Nit, tol=0.0):
    """
    x, J = cod_fns(y, h, H_func, Ht_func, lambda_param, Nit, tol=0.0)

    L1-regularized signal restoration using cyclic coordinate descent.
    Minimizes J(x) = ||y - H*x||^2 + lambda*||x||_1

    INPUT
    y            - observed signal
    h            - convolution filter coefficients
    H_func       - function handle for H
    Ht_func      - function handle for H'
    lambda_param - regularization parameter
    Nit          - number of coordinate sweeps
    tol          - optional early-stop tolerance on objective delta

    OUTPUT
    x            - deconvolved sparse signal
    J            - objective function per sweep
    """
    N = len(Ht_func(y))
    L = len(h)
    x = np.zeros(N)
    J = np.zeros(Nit)

    # Initialize residual r = y - Hx; with x=0 this is y.
    r = y.copy()
    h_norm_sq = np.sum(h * h)
    T = lambda_param / 2.0

    for k in range(Nit):
        for i in range(N):
            if h_norm_sq <= 1e-12:
                continue

            xi_old = x[i]
            rho = np.dot(h, r[i : i + L]) + h_norm_sq * xi_old
            xi_new = soft(rho, T) / h_norm_sq
            delta = xi_new - xi_old

            if delta != 0:
                r[i : i + L] = r[i : i + L] - h * delta
                x[i] = xi_new

        J[k] = np.sum(np.abs(r) ** 2) + lambda_param * np.sum(np.abs(x))

        if k > 0 and abs(J[k - 1] - J[k]) < tol:
            J = J[: k + 1]
            break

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
    np.random.seed(42)
    noise = np.random.normal(0, 0.03, len(y_clean))
    y = y_clean + noise

    # Implementing Coordinate Descent
    lambda_param = 0.1
    Nit = 200
    tol = 1e-8

    x, J = cod_fns(y, h, H_func, Ht_func, lambda_param, Nit, tol=tol)
    mse = np.mean((x - x_true) ** 2)
    print(f"Final objective: {J[-1]:.6f}")
    print(f"Reconstruction MSE: {mse:.6f}")

    # Visualizing
    plt.figure(figsize=(10, 8))

    plt.subplot(3, 1, 1)
    plt.stem(x_true, linefmt="k-", markerfmt="ko", basefmt="k-")
    plt.title("SPARSE SIGNAL")
    plt.xlim(0, 100)
    plt.ylim(0, 2.2)

    plt.subplot(3, 1, 2)
    plt.stem(y, linefmt="k-", markerfmt="ko", basefmt="k-")
    plt.title("OBSERVED SIGNAL")
    plt.xlim(0, 120)
    plt.ylim(-0.12, 0.55)

    plt.subplot(3, 1, 3)
    plt.stem(x, linefmt="k-", markerfmt="ko", basefmt="k-")
    plt.title("RESTORED SIGNAL")
    plt.xlim(0, 100)
    plt.ylim(0, 2.2)

    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 8))
    plt.plot(J)
    plt.title("OBJECTIVE FUNCTION")
    plt.xlim(0, len(J) - 1)
    plt.show()

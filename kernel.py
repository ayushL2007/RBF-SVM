import numpy as np

# k(x,z) = exp(-(x-z)^2/2s^2)
def kernel_x_z(x, z, sigma=1.0):
    if x.ndim == 2: 
        dist_sq = np.sum((x - z)**2, axis=1)
    else:
        dist_sq = np.sum((x - z)**2)
    return np.exp(-dist_sq / (2 * (sigma**2)))

class linear_kernel_svm():
    def __init__(self, X: np.ndarray, Y: np.ndarray, xi=1.0, lr=1e-3):
        self.X = X
        self.Y = np.where(Y <= 0, -1, 1)
        self.xi = xi
        self.lr = lr
        self.alpha = np.zeros(self.X.shape[0])
        self.b = 0

    def fit(self):
        n_samples = self.X.shape[0]

        for epoch in range(128):
            for i in range(n_samples):
                # Sum for all j k(x_i, x_j) = Sum for all j <x_i, x_j>
                ki = kernel_x_z(self.X, self.X[i])

                # f(x_i) = sum(alpha * y * K) + b 
                #k = <x_i, x_j> 
                prediction = np.sum(self.alpha * self.Y * ki) + self.b

                #Grad = 1 − y⁽ⁱ⁾ ∑ⱼ₌₁ᵐ αⱼ y⁽ʲ⁾ K(x⁽ⁱ⁾, x⁽ʲ⁾)
                gradient = 1 - self.Y[i] * prediction

                # 4. Update Alpha using Stochastic Gradient Descent
                self.alpha[i] += self.lr * gradient

                # 5. Regularize  0<=αⱼ<=ξ as part of L1 Reg. 
                self.alpha[i] = np.clip(self.alpha[i], 0, self.xi)

            # Update bias once per epoch based on the average error of support vectors
            self.b = np.mean(self.Y - np.array([np.sum(self.alpha * self.Y * kernel_x_z(self.X, x_k)) for x_k in self.X]))

    def predict(self, test_x: np.ndarray):
        n_test = test_x.shape[0]
        results = np.zeros(n_test)
        for i in range(n_test):
            ki = kernel_x_z(self.X, test_x[i])
            results[i] = np.sum(self.alpha * self.Y * ki) + self.b
        return results

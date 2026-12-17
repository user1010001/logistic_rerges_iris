import numpy as np
from sklearn.datasets import load_iris
from torch.nn.functional import cross_entropy

iris = load_iris()
mask=iris.target != 0
X=iris.data[mask]
y=iris.target[mask]
y = (iris.target[mask] == 2).astype(int)

X_train=X[:int(len(X)*0.8)]
y_train=y[:int(len(y)*0.8)]

X_test=X[int(len(X)*0.8):]
y_test=y[int(len(y)*0.8):]

class LogisticRegression:
    def __init__(self, lr, epochs):
        self.lr = lr
        self.epochs = epochs

    def model(self, X):
        z=X @ self.w + self.b
        U= 1/(1+np.exp(-z))
        return U

    def cross_entropy(self, y, U):
        eps = 1e-15
        U = np.clip(U, eps, 1 - eps)
        L = -(y * np.log(U) + (1 - y) * np.log(1 - U))
        return np.mean(L)

    def gradient(self ,X, y, U):
        n=len(y)
        new_w = self.w - self.lr * (X.T @ (U-y)) / n
        new_b = self.b - self.lr * np.mean(U-y)
        return new_w, new_b

    def fit(self, X, y):
        self.w = np.zeros(X.shape[1])
        self.b = 0.0

        for epoch in range(self.epochs):
            U = self.model(X)
            self.w, self.b = self.gradient(X, y, U)

            if epoch % 10 == 0:
                print(f"Эпоха {epoch}: loss = {self.cross_entropy(y, U):.4f}")


model=LogisticRegression(0.1, 1000)
model.fit(X_train, y_train)

g=[]
g=model.model(X_test)
for i in range(len(g)):
    if i > 0.5:
        g[i]=1
    else:
        g[i]=0


for i in range(len(g)):
    print(f"Предсказание: {int(g[i])}  Реальный ответ: {y_test[i]}")







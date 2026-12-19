"""Сравнение с эталоном (NumPy) + проверка конечными разностями, Lab 4."""

import numpy as np

HIDDEN = 16
LR = 0.01


def read_ckpt(path):
    with open(path) as f:
        dims = f.readline().split()
        assert dims == ["1", "16", "1"], f"неожиданные размеры сети: {dims}"
        values = [float(f.readline()) for _ in range(16 + 16 + 16 + 1)]
    values = np.array(values)
    w1 = values[0:16]
    b1 = values[16:32]
    w2 = values[32:48]
    b2 = values[48]
    return w1, b1, w2, b2


def read_pairs(path):
    xs, ys = [], []
    with open(path) as f:
        for line in f:
            x, y = map(float, line.split())
            xs.append(x)
            ys.append(y)
    return np.array(xs), np.array(ys)


def read_singles(path):
    with open(path) as f:
        return np.array([float(line) for line in f])


def forward(x, w1, b1, w2, b2):
    z1 = x[:, None] * w1[None, :] + b1[None, :]
    a1 = np.tanh(z1)
    y_hat = a1 @ w2 + b2
    return z1, a1, y_hat


def mse(y_hat, y):
    return float(np.mean((y_hat - y) ** 2))


def backward(x, y, w1, b1, w2, b2):
    n = len(x)
    z1, a1, y_hat = forward(x, w1, b1, w2, b2)
    d_out = (2.0 / n) * (y_hat - y)
    d_w2 = a1.T @ d_out
    d_b2 = d_out.sum()
    d_a1 = np.outer(d_out, w2)
    d_z1 = d_a1 * (1.0 - a1**2)
    d_w1 = (x[:, None] * d_z1).sum(axis=0)
    d_b1 = d_z1.sum(axis=0)
    return d_w1, d_b1, d_w2, d_b2


def main():
    x, y = read_pairs("fd_check/small5.txt")
    w1, b1, w2, b2 = read_ckpt("model_untrained.ckpt")

    print("=== 1. Forward + loss (сравнение с submission --mode eval) ===")
    _, _, y_hat_numpy = forward(x, w1, b1, w2, b2)
    y_hat_cuda = read_singles("fd_check/small5_pred_untrained.txt")
    diff = np.abs(y_hat_numpy - y_hat_cuda)
    print(f"y_hat (numpy):  {y_hat_numpy}")
    print(f"y_hat (cuda):   {y_hat_cuda}")
    print(f"макс. расхождение: {diff.max():.3e}")
    print(f"MSE (numpy, случайные веса): {mse(y_hat_numpy, y):.6f}")

    print("\n=== 2. Аналитический градиент (NumPy) ===")
    d_w1, d_b1, d_w2, d_b2 = backward(x, y, w1, b1, w2, b2)
    print(f"dW1 (аналитика): {d_w1}")
    print(f"ненулевой градиент скрытого слоя: {np.any(d_w1 != 0)}")

    print("\n=== 3. Проверка конечными разностями ===")
    eps = 1e-3

    def loss_with_perturbed(param_name, index, delta):
        pw1, pb1, pw2, pb2 = w1.copy(), b1.copy(), w2.copy(), b2
        if param_name == "w1":
            pw1[index] += delta
        elif param_name == "b1":
            pb1[index] += delta
        elif param_name == "w2":
            pw2[index] += delta
        elif param_name == "b2":
            pb2 += delta
        _, _, y_hat = forward(x, pw1, pb1, pw2, pb2)
        return mse(y_hat, y)

    checks = [("w1", 0, d_w1[0]), ("b1", 0, d_b1[0]), ("w2", 0, d_w2[0]), ("b2", 0, d_b2)]
    all_ok = True
    for name, idx, analytic in checks:
        loss_plus = loss_with_perturbed(name, idx, eps)
        loss_minus = loss_with_perturbed(name, idx, -eps)
        numeric = (loss_plus - loss_minus) / (2 * eps)
        ok = abs(numeric - analytic) < 1e-3
        all_ok &= ok
        print(
            f"{name}[{idx}]: аналитика={analytic:+.6f}  "
            f"конечные разности={numeric:+.6f}  {'OK' if ok else 'FAIL'}"
        )
    print("Все проверки конечными разностями:", "OK" if all_ok else "FAIL")

    print("\n=== 4. Веса после одного шага SGD (сравнение с submission --mode train) ===")
    w1_new = w1 - LR * d_w1
    b1_new = b1 - LR * d_b1
    w2_new = w2 - LR * d_w2
    b2_new = b2 - LR * d_b2

    w1_cuda, b1_cuda, w2_cuda, b2_cuda = read_ckpt("fd_check/small5_after1step.ckpt")

    for name, numpy_val, cuda_val in [
        ("W1", w1_new, w1_cuda),
        ("b1", b1_new, b1_cuda),
        ("W2", w2_new, w2_cuda),
        ("b2", np.array([b2_new]), np.array([b2_cuda])),
    ]:
        d = np.abs(numpy_val - cuda_val).max()
        print(f"{name}: макс. расхождение после одного шага SGD = {d:.3e}")


if __name__ == "__main__":
    main()

import statistics


def read_pairs(path):
    xs, ys = [], []
    with open(path) as f:
        for line in f:
            x, y = map(float, line.split())
            xs.append(x)
            ys.append(y)
    return xs, ys


def read_singles(path):
    with open(path) as f:
        return [float(line) for line in f]


def mse(pred, true):
    return sum((p - t) ** 2 for p, t in zip(pred, true)) / len(true)


train_x, train_y = read_pairs("train.txt")
val_x, val_y = read_pairs("val.txt")
test_x, test_y = read_pairs("test.txt")

val_pred = read_singles("val_predictions.txt")
test_pred = read_singles("test_predictions.txt")
test_pred_untrained = read_singles("test_predictions_untrained.txt")

train_mean_y = statistics.mean(train_y)
const_pred = [train_mean_y] * len(test_y)

print(f"val MSE (обученная сеть):        {mse(val_pred, val_y):.6f}")
print(f"test MSE (обученная сеть):       {mse(test_pred, test_y):.6f}")
print(f"test MSE (необученная сеть):     {mse(test_pred_untrained, test_y):.6f}")
print(f"test MSE (константа = mean(train_y)={train_mean_y:.4f}): {mse(const_pred, test_y):.6f}")

print("\nНесколько примеров (test):")
for i in range(5):
    print(f"x={test_x[i]:+.4f}  sin(x)={test_y[i]:+.4f}  pred={test_pred[i]:+.4f}")

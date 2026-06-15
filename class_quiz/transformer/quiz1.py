import numpy as np

# 为了输出更清晰
np.set_printoptions(precision=4, suppress=True)

# 输入矩阵 I，也可以记作 X
# 每一列是一个输入向量 x1, x2, x3
X = np.array([
    [1, 0, 1],
    [0, 2, 1],
    [1, 0, 1],
    [0, 2, 1]
], dtype=float)

# Wq
Wq = np.array([
    [1, 1, 0, 0],
    [0, 0, 0, 1],
    [1, 0, 1, 1]
], dtype=float)

# Wk
Wk = np.array([
    [0, 1, 0, 1],
    [0, 1, 1, 1],
    [1, 0, 0, 0]
], dtype=float)

# Wv
Wv = np.array([
    [0, 0, 1, 1],
    [2, 3, 0, 1],
    [0, 0, 3, 0]
], dtype=float)


def softmax(x, axis=0):
    """
    对指定维度做 softmax。
    这里 axis=0 表示对每一列做 softmax。
    因为 A = K^T Q，A 的每一列对应一个 Query 对所有 Key 的注意力分数。
    """
    x_shift = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x_shift)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


# 计算 Q, K, V
Q = Wq @ X
K = Wk @ X
V = Wv @ X

# 计算注意力分数矩阵 A = K^T Q
A = K.T @ Q

# 对 A 做 softmax，得到 A'
A_prime = softmax(A, axis=0)

# 最终输出 O = V A'
O = V @ A_prime


print("X =")
print(X)

print("\nQ = Wq @ X =")
print(Q)

print("\nK = Wk @ X =")
print(K)

print("\nV = Wv @ X =")
print(V)

print("\nA = K.T @ Q =")
print(A)

print("\nA' = softmax(A) =")
print(A_prime)

print("\nO = V @ A' =")
print(O)
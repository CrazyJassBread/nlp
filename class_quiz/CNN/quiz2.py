import numpy as np

def text_convolution(input_matrix, kernel, stride=1):
    # 获取输入和卷积核的尺寸
    n_rows, d_cols = input_matrix.shape
    k_rows, k_cols = kernel.shape
    
    # 检查维度是否匹配：在 NLP 卷积中，核的列数必须等于输入向量的列数
    if d_cols != k_cols:
        raise ValueError("卷积核的列数必须与输入矩阵的列数一致")
    
    # 计算输出的高度 (纵向滑动的次数)
    out_h = (n_rows - k_rows) // stride + 1
    
    # 初始化输出结果（一维卷积的结果是一个长度为 out_h 的向量）
    output = np.zeros(out_h)
    
    # 执行卷积计算
    for i in range(out_h):
        # 提取窗口区域 (k_rows x d_cols)
        window = input_matrix[i*stride : i*stride + k_rows, :]
        # 点乘并求和
        output[i] = np.sum(window * kernel)
        
    return output

# 1. 定义 N x 4 输入矩阵 (单词 Embedding)
# 这里假设 N=7 (tentative 到 open)
input_data = np.array([
    [ 0.2,  0.1, -0.3,  0.4], # tentative
    [ 0.5,  0.2, -0.3, -0.1], # deal
    [-0.1, -0.3, -0.2,  0.4], # reached
    [ 0.3, -0.3,  0.1,  0.1], # to
    [ 0.2, -0.3,  0.4,  0.2], # keep
    [ 0.1,  0.2, -0.1, -0.1], # government
    [-0.4, -0.4,  0.2,  0.3]  # open
])

# 2. 定义 3 x 4 卷积核
kernel_data = np.array([
    [ 3,  1,  2, -3],
    [-1,  2,  1, -3],
    [ 1,  1, -1,  1]
])

# 3. 计算结果 (默认 Stride=1, Padding=0)
result = text_convolution(input_data, kernel_data)

print("卷积计算结果 (输出向量):")
print(result)

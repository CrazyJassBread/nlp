import numpy as np

def convolve2d(image, kernel, stride=1, padding=0):
    # 如果有 padding，需要先对原图进行填充（此题 padding=0）
    if padding > 0:
        image = np.pad(image, ((padding, padding), (padding, padding)), mode='constant')

    # 获取输入图像和卷积核的尺寸
    img_h, img_w = image.shape
    kernel_h, kernel_w = kernel.shape

    # 计算输出特征图的尺寸
    # 公式: Output = (Input - Kernel + 2*Padding) / Stride + 1
    out_h = (img_h - kernel_h) // stride + 1
    out_w = (img_w - kernel_w) // stride + 1

    # 初始化输出矩阵
    output = np.zeros((out_h, out_w))

    # 执行卷积计算（滑动窗口）
    for i in range(out_h):
        for j in range(out_w):
            # 提取当前窗口区域
            curr_region = image[i*stride : i*stride+kernel_h, 
                                j*stride : j*stride+kernel_w]
            # 点乘并求和
            output[i, j] = np.sum(curr_region * kernel)
            
    return output

# 1. 定义 6x6 输入图像
input_image = np.array([
    [3, 0, 1, 2, 7, 4],
    [1, 5, 8, 9, 3, 1],
    [2, 7, 2, 5, 1, 3],
    [0, 1, 3, 1, 7, 8],
    [4, 2, 1, 6, 2, 8],
    [2, 4, 5, 2, 3, 9]
])

# 2. 定义 3x3 卷积核 (这是一个经典的垂直边缘检测算子/Prewitt 算子)
kernel = np.array([
    [1, 0, -1],
    [1, 0, -1],
    [1, 0, -1]
])

# 3. 执行计算 (Padding=0, Stride=1)
result = convolve2d(input_image, kernel, stride=1, padding=0)

print("卷积后的输出矩阵 (4x4):")
print(result)
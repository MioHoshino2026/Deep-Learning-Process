#多层感知机MLP和反向传播
import numpy as np
import matplotlib.pyplot as plt

#定义Sigmoid激活函数
def sigmoid(x):
    return 1 / ( 1 + np.exp(-x) )

def sigmoid_derivative(x):
    return x*(1-x)

#训练数据:XOR问题
X = np.array([[0,0],[0,1],[1,0],[1,1]])  #输入
y = np.array([[0],[1],[1],[0]])          #输出

#初始化权重和偏置
np.random.seed(1)
W1 = np.random.randn(2,3)   #输入层到隐藏层权重
b1 = np.zeros((1,3))        #隐藏层偏置
W2 = np.random.randn(3,1)   #隐藏层到输出层权重
b2 = np.zeros((1,1))        #输出层偏置

#参数
eta = 0.1           #学习率
epochs = 10000      #训练轮数
losses = []         #记录损失

#训练
for epoch in range(epochs):
    #前向传播
    z1 = np.dot(X,W1) + b1    #隐藏层输入
    a1 = sigmoid(z1)          #隐藏层输出
    z2 = np.dot(a1,W2) + b2   #输出层输入
    a2 = sigmoid(z2)          #输出层输出

    #计算损失
    loss = 0.5 * np.mean(( y - a2 )**2)
    losses.append(loss)

    #反向传播
    d_a2 = a2 - y                                      #输出层误差
    d_z2 = d_a2 * sigmoid_derivative(a2)               #输出层梯度
    d_W2 = np.dot(a1.T , d_z2)                         #W2梯度
    d_b2 = np.sum(d_z2 , axis = 0 , keepdims = True)   #b2梯度

    d_a1 = np.dot(d_z2 , W2.T)                         #隐藏层误差
    d_z1 = d_a1 * sigmoid_derivative(a1)               #隐藏层梯度
    d_W1 = np.dot(X.T , d_z1)                          #W1梯度
    d_b1 = np.sum(d_z1 , axis = 0 , keepdims = True)   #b1梯度

    #更新权重和偏置
    W2 -= eta * d_W2
    b2 -= eta * d_b2
    W1 -= eta * d_W1
    b1 -= eta * d_b1

    #每1000轮打印一次损失
    if epoch % 1000 == 0:
        print(f"Epoch {epoch}, Loss: {loss:.6f}")

#测试
print("\nResults Predicting: ")
print(a2.round(2))

#可视化损失曲线
plt.plot(losses)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss Over Time")
plt.show()
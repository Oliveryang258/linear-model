import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
#已知的训练集数据
x_data = [1.0,2.0,3.0]
y_data = [2.0,4.0,6.0]
#准备用来测试的参数范围
w_list = np.arange(0.0,4.0,0.1)
b_list = np.arange(0.0,2.0,0.1)

#绘制三维曲面图
W,B = np.meshgrid(w_list,b_list)
MSE_list = np.zeros_like(W)

def forward(x,w,b):
    return (x*w + b)

def loss(x,y,w,b):
    y_predict = forward(x,w,b)
    y_delt = y_predict - y
    return y_delt * y_delt

#遍历w和b来得到所有MSE
for w in range(W.shape[0]):
    for b in range(W.shape[1]):
        print("w=",w)
        print("b=",b)
        l_sum = 0
        for x_val,y_val in zip(x_data,y_data):
            loss_val = loss(x_val,y_val,w,b)
            l_sum += loss_val
            print('\t',x_val,y_val,loss_val)
        print("MSE = ",loss_val / len(x_data))
        #新建一个w,b的空列表，把w和b的值都塞进去，方便后面画图
        MSE_list[w,b] = (loss_val / len(x_data))




# 创建一个新的图形窗口
fig = plt.figure(figsize=(10,8))
# fig: 图形对象
# plt.figure(): 创建新图形
# figsize=(10, 8): 设置图形大小为10英寸宽，8英寸高

# 在图形中添加一个3D子图
ax = fig.add_subplot(1,1,1, projection='3d')

# 在3D坐标轴上绘制曲面
surf = ax.plot_surface(W, B, MSE_list, cmap='viridis')
# surf: 曲面对象（用于后续的颜色条设置）
# ax.plot_surface(): 绘制3D曲面
# X, Y, Z: 曲面的坐标数据
# cmap='viridis': 使用'viridis'颜色映射（蓝-绿-黄渐变色）

# 添加颜色条
plt.colorbar(surf)
# plt.colorbar(): 创建颜色条
# surf: 指定颜色条对应的曲面对象
# 颜色条显示Z值对应的颜色

# 设置坐标轴标签和标题
ax.set_xlabel('Weight (w)')
ax.set_ylabel('Bias (b)')
ax.set_zlabel('MSE Loss')
ax.set_title('linear model')
# ax.set_title(): 设置当前坐标轴的标题
# 标题内容描述了这是使用meshgrid创建的3D曲面图

plt.show()
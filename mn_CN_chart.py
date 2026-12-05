import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from Preference_Approval import Preference_Approval, dataset

def count_unique_preference_orders(PI):
    """
    统计PI数组中不同的RA（Rank-Approval）结构数量
    RA结构定义为（排名列表，批准列表）的组合
    """
    n_agents, n_attributes, n_alternatives, _ = PI.shape
    ra_set = set()
    
    # 遍历所有个体和属性，提取RA结构
    for i in range(n_agents):
        for s in range(n_attributes):
            # 提取排名列表和批准列表，转换为可哈希的元组
            rank_list = tuple(PI[i, s, :, 0])
            approval_list = tuple(PI[i, s, :, 1])
            # 将RA结构加入集合（自动去重）
            ra_set.add((rank_list, approval_list))
    
    return len(ra_set)

def generate_initial_pis(n_agents, n_attributes, n_alternatives, num_experiments):
    """生成初始PI矩阵（根据当前n和m动态调整）"""
    for _ in range(num_experiments):
        pi = np.zeros((n_agents, n_attributes, n_alternatives, 2), dtype=object)
        initial_PI, v, b, x = dataset(PI=pi)
        yield initial_PI, v, b, x

def create_n_m_3d_surface(n_range=np.arange(5, 30, 6),  # 代理数量范围
                          m_range=np.arange(2, 10, 5),   # 替代方案数量范围
                          n_attributes=1, 
                          num_iterations=30, 
                          num_experiments=200,
                          fixed_eps=0.4, 
                          fixed_alpha=0.3):
    """
    绘制n（代理数量）和m（替代方案数量）对最终共识偏好序数量(CN)影响的三维曲面图
    """
    # 初始化结果矩阵（行：m，列：n）
    result_matrix = np.zeros((len(m_range), len(n_range)))
    
    # 固定beta值（由alpha推导）
    fixed_beta = 1 - fixed_alpha
    
    # 遍历n和m的所有组合
    for i, m in enumerate(m_range):
        for j, n in enumerate(n_range):
            total_unique_orders = 0
            
            # 多次实验取平均
            for (initial_PI, v, b, x) in generate_initial_pis(
                n_agents=n,
                n_attributes=n_attributes,
                n_alternatives=m,
                num_experiments=num_experiments
            ):
                # 初始化模型并执行迭代
                model = Preference_Approval(V=v, B=b, X=x, PI=initial_PI)
                for _ in range(num_iterations):
                    model.Params_analysis_evolution(
                        eps=fixed_eps,
                        alpha=fixed_alpha,
                        beta=fixed_beta
                    )
                
                # 计算当前实验的独特偏好序数量
                final_PI = model.get_PI_now()
                unique_count = count_unique_preference_orders(final_PI)
                total_unique_orders += unique_count
                
                # 释放内存
                del model, final_PI
            
            # 计算平均值并存储
            avg_unique_orders = total_unique_orders / num_experiments
            result_matrix[i, j] = avg_unique_orders
            print(f"Processed n={n}, m={m}, Avg. Unique Preference Orders: {avg_unique_orders:.2f}")
    
    # 绘制三维曲面图
    X, Y = np.meshgrid(n_range, m_range)
    Z = result_matrix
    
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # 创建曲面图，添加颜色映射
    surf = ax.plot_surface(X, Y, Z, cmap='coolwarm', 
                          edgecolor='k', linewidth=0.5,
                          alpha=0.8)  # 轻微透明以便观察背面

    # 添加颜色条显示数值对应关系
    cbar = fig.colorbar(surf, ax=ax, shrink=0.7, aspect=10)
    
    # 设置坐标轴标签和标题
    ax.set_title('CN', fontsize=24)
    ax.set_xlabel('n', fontsize=20, labelpad=10)
    ax.set_ylabel('m', fontsize=20, labelpad=10)
    
    # 设置刻度
    ax.set_xticks(n_range)
    ax.set_yticks(m_range)
    
    # 设置刻度字体大小
    ax.tick_params(axis='x', labelsize=16)
    ax.tick_params(axis='y', labelsize=16)
    ax.tick_params(axis='z', labelsize=16)
    
    # 调整视角
    ax.view_init(elev=30, azim=45)
    
    plt.tight_layout()
    return result_matrix

if __name__ == "__main__":
    # 可自定义n和m的范围
    n_values = np.arange(5, 35, 5)    # 代理数量：5,10,...,30
    m_values = np.arange(2, 12, 2)    # 替代方案数量：2,4,...,10
    result = create_n_m_3d_surface(n_range=n_values, m_range=m_values)
    plt.show()
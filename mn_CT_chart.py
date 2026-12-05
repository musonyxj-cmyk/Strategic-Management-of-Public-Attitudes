import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from Preference_Approval import Preference_Approval, dataset

def is_consensus_reached(PI):
    """判断是否达成共识（所有代理的偏好完全一致）"""
    n_agents, n_attributes, n_alternatives, _ = PI.shape
    
    # 检查所有代理在所有属性和替代方案上的偏好是否完全一致
    for attr in range(n_attributes):
        for alt in range(n_alternatives):
            # 检查排序是否一致
            ranks = PI[:, attr, alt, 0]
            if not np.all(ranks == ranks[0]):
                return False
            # 检查批准状态是否一致
            approvals = PI[:, attr, alt, 1]
            if not np.all(approvals == approvals[0]):
                return False
    return True

def generate_initial_pis(n_agents, n_attributes, n_alternatives, num_experiments):
    """生成初始PI矩阵（根据当前n和m动态调整）"""
    for _ in range(num_experiments):
        pi = np.zeros((n_agents, n_attributes, n_alternatives, 2), dtype=object)
        initial_PI, v, b, x = dataset(PI=pi)
        yield initial_PI, v, b, x

def create_n_m_3d_surface(n_range=np.arange(5, 30, 6),  # 代理数量范围
                          m_range=np.arange(2, 10, 5),   # 替代方案数量范围
                          n_attributes=1,
                          max_iterations=100,  # 最大迭代次数（防止无限循环）
                          num_experiments=200,
                          fixed_eps=0.4, 
                          fixed_alpha=0.3):
    """
    绘制n（代理数量）和m（替代方案数量）对平均共识达成时间(CT)影响的三维曲面图
    """
    # 初始化结果矩阵（行：m，列：n）
    result_matrix = np.zeros((len(m_range), len(n_range)))
    
    # 固定beta值（由alpha推导）
    fixed_beta = 1 - fixed_alpha
    
    # 遍历n和m的所有组合
    for i, m in enumerate(m_range):
        for j, n in enumerate(n_range):
            total_time = 0
            
            # 多次实验取平均
            for (initial_PI, v, b, x) in generate_initial_pis(
                n_agents=n,
                n_attributes=n_attributes,
                n_alternatives=m,
                num_experiments=num_experiments
            ):
                # 初始化模型
                model = Preference_Approval(V=v, B=b, X=x, PI=initial_PI)
                consensus_time = max_iterations  # 默认为最大迭代次数（未达成共识）
                
                # 迭代直到达成共识或达到最大迭代次数
                for t in range(max_iterations):
                    model.Params_analysis_evolution(
                        eps=fixed_eps,
                        alpha=fixed_alpha,
                        beta=fixed_beta
                    )
                    
                    # 检查是否达成共识
                    current_PI = model.get_PI_now()
                    if is_consensus_reached(current_PI):
                        consensus_time = t + 1  # 记录达成共识的迭代次数（+1因为从0开始计数）
                        break
                
                total_time += consensus_time
                # 释放内存
                del model, current_PI
            
            # 计算平均共识达成时间并存储
            avg_time = total_time / num_experiments
            result_matrix[i, j] = avg_time
            print(f"Processed n={n}, m={m}, Avg. Consensus Time: {avg_time:.2f}")
    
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
    ax.set_title('CT', fontsize=24)  # 标题改为CT
    ax.set_xlabel('n', fontsize=20, labelpad=10)
    ax.set_ylabel('m', fontsize=20, labelpad=10)
    
    # 设置刻度
    ax.set_xticks(n_range)
    ax.set_yticks(m_range)

    ax.tick_params(axis='x', labelsize=16)  # x轴刻度字体
    ax.tick_params(axis='y', labelsize=16)  # y轴刻度字体
    ax.tick_params(axis='z', labelsize=16)  # z轴刻度字体
    
    # 调整视角
    ax.view_init(elev=30, azim=45)
    
    plt.tight_layout()
    return result_matrix

if __name__ == "__main__":
    # 可自定义n和m的范围
    n_values = np.arange(5, 35, 5)    # 代理数量：5,10,...,30
    m_values = np.arange(2, 12, 2)    # 替代方案数量：2,4,...,10
    result = create_n_m_3d_surface(
        n_range=n_values, 
        m_range=m_values,
        max_iterations=100  # 可根据需要调整最大迭代次数
    )
    plt.show()
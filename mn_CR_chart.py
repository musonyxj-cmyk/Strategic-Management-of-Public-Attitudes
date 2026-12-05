import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from Preference_Approval import Preference_Approval, dataset

def calculate_consensus_rate(PI):
    """
    计算共识率CR：所有个体对之间的公理距离小于等于阈值的比例
    参考heat_chart文件的共识率计算方式
    """
    n_agents, n_attributes, n_alternatives, _ = PI.shape

    # 向量化比较操作，减少循环次数
    for attr in range(n_attributes):
        for alt in range(n_alternatives):
            ranks = PI[:, attr, alt, 0]
            approvals = PI[:, attr, alt, 1]
            if not (np.all(ranks == ranks[0]) and np.all(approvals == approvals[0])):
                return 0.0
    return 1.0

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
                          fixed_alpha=0.3,
                          consensus_threshold=0.5):  # 新增共识率阈值参数
    """
    绘制n（代理数量）和m（替代方案数量）对共识率CR影响的三维曲面图
    """
    # 初始化结果矩阵（行：m，列：n）
    result_matrix = np.zeros((len(m_range), len(n_range)))
    
    # 固定beta值（由alpha推导）
    fixed_beta = 1 - fixed_alpha
    
    # 遍历n和m的所有组合
    for i, m in enumerate(m_range):
        for j, n in enumerate(n_range):
            total_cr = 0
            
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
                
                # 计算当前实验的共识率CR
                final_PI = model.get_PI_now()
                cr = calculate_consensus_rate(final_PI)
                total_cr += cr
                
                # 释放内存
                del model, final_PI
            
            # 计算平均值并存储
            result_matrix[i, j] = total_cr / num_experiments
            print(f"Processed n={n}, m={m}, Avg. Consensus Rate: {result_matrix[i, j]:.2f}")
    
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
    ax.set_title('CR', fontsize=24)  # 标题从CD改为CR
    ax.set_xlabel('n', fontsize=20, labelpad=10)
    ax.set_ylabel('m', fontsize=20, labelpad=10)
    
    # 设置刻度
    ax.set_xticks(n_range)
    ax.set_yticks(m_range)
    ax.set_zlim(0, 1)  # 共识率范围在0到1之间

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
        consensus_threshold=0.5  # 可根据需要调整共识阈值
    )
    plt.show()
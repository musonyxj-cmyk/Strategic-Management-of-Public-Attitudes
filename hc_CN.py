import numpy as np
import matplotlib.pyplot as plt
from Preference_Approval import Preference_Approval, dataset

def count_distinct_ra_structures(PI):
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
    """生成初始PI矩阵的生成器"""
    for _ in range(num_experiments):
        pi = np.zeros((n_agents, n_attributes, n_alternatives, 2), dtype=object)
        initial_PI, v, b, x = dataset(PI=pi)
        yield initial_PI, v, b, x

def create_ra_structures_heatmap(n_agents=20, n_attributes=1, n_alternatives=6, 
                                num_iterations=30, num_experiments=200):
    """
    创建等高图显示不同alpha和eps下的不同RA结构数量
    """
    alpha_range = np.linspace(0, 1, 10)
    eps_range = np.linspace(0, 1, 10)
    
    # 初始化结果矩阵
    avg_ra_counts = np.zeros((len(eps_range), len(alpha_range)))

    # 遍历每个参数组合
    for i, eps in enumerate(eps_range):
        for j, alpha in enumerate(alpha_range):
            beta = 1 - alpha
            total_ra_count = 0
            
            # 多次实验取平均
            for (initial_PI, v, b, x) in generate_initial_pis(n_agents, n_attributes, n_alternatives, num_experiments):
                model = Preference_Approval(V=v, B=b, X=x, PI=initial_PI)
                for _ in range(num_iterations):
                    model.Params_analysis_evolution(eps=eps, alpha=alpha, beta=beta)
                
                # 获取最终PI并计算不同RA结构数量
                final_PI = model.get_PI_now()
                ra_count = count_distinct_ra_structures(final_PI)
                total_ra_count += ra_count
                
                del model, final_PI
            
            # 计算平均值
            avg_ra = total_ra_count / num_experiments
            avg_ra_counts[i, j] = avg_ra
            print(f"Processing alpha={alpha:.3f}, eps={eps:.3f}, Avg. RA Structures: {avg_ra:.1f}")

    # 绘制等高图
    X, Y = np.meshgrid(alpha_range, eps_range)
    Z = avg_ra_counts

    plt.figure(figsize=(10, 6))
    contour_filled = plt.contourf(X, Y, Z, levels=20, cmap="viridis")
    contour_lines = plt.contour(X, Y, Z, levels=10, colors='black', linewidths=0.5)
    plt.clabel(contour_lines, inline=True, fontsize=8)
    plt.colorbar(contour_filled)
    plt.title('CN', fontsize=24)
    plt.xlabel('α', fontsize=20)
    plt.ylabel('ε', fontsize=20)
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)

    return avg_ra_counts

if __name__ == "__main__":
    avg_ra_counts = create_ra_structures_heatmap()
    plt.tight_layout()
    plt.show()
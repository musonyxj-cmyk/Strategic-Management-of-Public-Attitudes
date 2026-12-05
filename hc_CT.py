import numpy as np
import matplotlib.pyplot as plt
from Preference_Approval import Preference_Approval, dataset

def calculate_consensus_time(PI, max_iterations):
    """
    Calculate the iteration at which consensus is reached.
    Consensus is reached when all agents have identical preferences.
    
    Args:
        PI: Preference-approval matrix of shape (n_agents, n_attributes, n_alternatives, 2)
        max_iterations: Maximum number of iterations (used if no consensus is reached)
        
    Returns:
        int: Iteration number when consensus was reached, or max_iterations if not reached
    """
    n_agents, n_attributes, n_alternatives, _ = PI.shape
    
    # 向量化比较操作，减少循环次数
    for attr in range(n_attributes):
        for alt in range(n_alternatives):
            ranks = PI[:, attr, alt, 0]
            approvals = PI[:, attr, alt, 1]
            if not (np.all(ranks == ranks[0]) and np.all(approvals == approvals[0])):
                return max_iterations  # 未达成共识
    return 0  # 已达成共识

def generate_initial_pis(n_agents, n_attributes, n_alternatives, num_experiments):
    """生成初始PI矩阵的生成器，避免一次性创建所有矩阵"""
    for _ in range(num_experiments):
        pi = np.zeros((n_agents, n_attributes, n_alternatives, 2), dtype=object)
        initial_PI, v, b, x = dataset(PI=pi)
        yield initial_PI, v, b, x

def create_alpha_beta_heatmap(n_agents=20, n_attributes=1, n_alternatives=6, num_iterations=30, num_experiments=200):
    """
    Create a heatmap showing consensus time for different alpha and beta values.
    
    Args:
        n_agents: Number of agents
        n_attributes: Number of attributes
        n_alternatives: Number of alternatives
        num_iterations: Number of evolution iterations
        eps: Confidence threshold
        num_experiments: Number of experiments to run for each alpha-beta combination
    """
    
    # 减少参数网格密度，可根据需要调整
    alpha_range = np.linspace(0, 1, 10)  # 从100减少到50
    eps_range = np.linspace(0, 1, 10)    # 从100减少到50
    
    # Initialize results matrix
    consensus_times = np.zeros((len(eps_range), len(alpha_range)))  # 交换行列以匹配循环顺序

    # 对每个alpha-eps组合进行计算
    for i, eps in enumerate(eps_range):
        for j, alpha in enumerate(alpha_range):
            beta = 1 - alpha
            total_time = 0
            
            # 使用生成器逐个处理实验，减少内存占用
            for k, (initial_PI, v, b, x) in enumerate(generate_initial_pis(n_agents, n_attributes, n_alternatives, num_experiments)):
                # 直接创建模型而不是预存储
                model = Preference_Approval(V=v, B=b, X=x, PI=initial_PI)
                
                # 执行迭代并检查每次迭代后的共识状态
                reached_consensus = False
                for iter_count in range(num_iterations):
                    model.Params_analysis_evolution(eps=eps, alpha=alpha, beta=beta)
                    current_PI = model.get_PI_now()
                    if calculate_consensus_time(current_PI, num_iterations) == 0:
                        total_time += iter_count + 1  # 迭代从1开始计数
                        reached_consensus = True
                        break
                
                # 如果未达成共识，记录最大迭代次数
                if not reached_consensus:
                    total_time += num_iterations
                
                # 手动释放不再使用的大型对象
                del model, current_PI
            
            # Calculate average consensus time
            avg_consensus_time = total_time / num_experiments
            consensus_times[i, j] = avg_consensus_time
            print(f"Processing alpha={alpha:.3f}, eps={eps:.3f}, Avg. Consensus Time: {avg_consensus_time:.1f}")

    # Create heatmap
    X, Y = np.meshgrid(alpha_range, eps_range)
    Z = consensus_times

    plt.figure(figsize=(10, 6))
    contour_filled=plt.contourf(X,Y,Z,levels=20,cmap="viridis")
    contour_lines=plt.contour(X,Y,Z,levels=10,colors='black',linewidths=0.5)
    plt.clabel(contour_lines,inline=True,fontsize=8)
    plt.colorbar(contour_filled)
    plt.title('CT',fontsize=24)
    plt.xlabel('α',fontsize=20)
    plt.ylabel('ε',fontsize=20)
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)

    return consensus_times

if __name__ == "__main__":
    # Create and display the heatmap
    consensus_times = create_alpha_beta_heatmap()
    plt.show()
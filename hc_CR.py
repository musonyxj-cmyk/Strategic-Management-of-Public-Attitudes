import numpy as np
import matplotlib.pyplot as plt
from Preference_Approval import Preference_Approval, dataset

def calculate_consensus_rate(PI):
    """
    Calculate whether consensus is reached in the current state.
    Consensus is reached when all agents have identical preferences.

    Args:
        PI: Preference-approval matrix of shape (n_agents, n_attributes, n_alternatives, 2)

    Returns:
        int: 1 if consensus is reached, 0 otherwise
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
    """生成初始PI矩阵的生成器，避免一次性创建所有矩阵"""
    for _ in range(num_experiments):
        pi = np.zeros((n_agents, n_attributes, n_alternatives, 2), dtype=object)
        initial_PI, v, b, x = dataset(PI=pi)
        yield initial_PI, v, b, x

def create_alpha_beta_heatmap(n_agents=20, n_attributes=1, n_alternatives=6, num_iterations=30, num_experiments=200):
    """
    Create a heatmap showing consensus rates for different alpha and beta values.

    Args:
        n_agents: Number of agents
        n_attributes: Number of attributes
        n_alternatives: Number of alternatives
        num_iterations: Number of evolution iterations
        eps: Confidence threshold
        num_experiments: Number of experiments to run for each alpha-beta combination
    """

    # 减少参数网格密度
    alpha_range = np.linspace(0, 1, 10)  # 从100减少到50
    eps_range = np.linspace(0, 1, 10)    # 从100减少到50

    consensus_rates = np.zeros((len(eps_range), len(alpha_range)))  # 交换行列以匹配循环顺序

    # 对每个alpha-eps组合进行计算
    for i, eps in enumerate(eps_range):
        for j, alpha in enumerate(alpha_range):
            beta = 1 - alpha
            consensus_count = 0

            for k, (initial_PI, v, b, x) in enumerate(generate_initial_pis(n_agents, n_attributes, n_alternatives, num_experiments)):
                # 直接创建模型而不是预存储
                model = Preference_Approval(V=v, B=b, X=x, PI=initial_PI)

                for _ in range(num_iterations):
                    model.Params_analysis_evolution(eps=eps, alpha=alpha, beta=beta)

                final_PI = model.get_PI_now()
                consensus_count += calculate_consensus_rate(final_PI)

                # 手动释放不再使用的大型对象
                del model, final_PI

            # Calculate consensus rate
            consensus_rates[i, j] = consensus_count / num_experiments
            print(f"Processing alpha={alpha:.3f}, eps={eps:.3f}, Consensus Rate: {consensus_rates[i, j]:.3f}")

    # # Create heatmap
    # plt.figure(figsize=(10, 8))
    # plt.imshow(consensus_rates, cmap='viridis', origin='lower', aspect='auto')
    # plt.colorbar(label='CR')

    # # Set axis labels and ticks
    # plt.ylabel('ε', fontsize=12)
    # plt.xlabel('α', fontsize=12)
    # plt.xticks(np.linspace(0, len(alpha_range)-1, 11), [f"{x:.1f}" for x in np.linspace(0, 1, 11)])
    # plt.yticks(np.linspace(0, len(eps_range)-1, 11), [f"{x:.1f}" for x in np.linspace(0, 1, 11)])

    # plt.tight_layout()
    # plt.savefig("500.png", dpi=300, bbox_inches='tight')

    X, Y = np.meshgrid(alpha_range, eps_range)
    Z = consensus_rates

    plt.figure(figsize=(10, 6))
    contour_filled=plt.contourf(X,Y,Z,levels=20,cmap="viridis")
    contour_lines=plt.contour(X,Y,Z,levels=10,colors='black',linewidths=0.5)
    plt.clabel(contour_lines,inline=True,fontsize=8)
    plt.colorbar(contour_filled)
    plt.title('CR',fontsize=24)
    plt.xlabel('α',fontsize=20)
    plt.ylabel('ε',fontsize=20)
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)

    return consensus_rates

if __name__ == "__main__":
    # Create and display the heatmap
    consensus_rates = create_alpha_beta_heatmap()
    plt.show()
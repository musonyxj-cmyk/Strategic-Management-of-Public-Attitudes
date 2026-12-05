import numpy as np
import logging
import networkx as nx

class Preference_Approval:
    def __init__(self, V: list, B: list, X: list, PI: np.ndarray, 
                 network_type='complete',  # 网络类型：'complete'(全连接)、'er'(ER)、'ba'(BA)、'ws'(小世界)
                 network_params=None,  # 网络参数：不同网络类型需要的参数
                 max_history=10):
        self.V = V  # 个体
        self.B = B  # 属性
        self.X = X  # 替代方案
        self.n = len(V)  # 个体数量
        self.p = len(B)  # 属性数量
        self.m = len(X)  # 替代方案数量

        self.network_type = network_type
        default_params = {
            'er': 0.3,        # ER网络的连接概率
            'ba': 2,          # BA网络的每次新增边数
            'ws': (4, 0.3)    # 小世界网络的(每个节点的近邻数, 重连概率)
        }
        if network_params is None:
            self.network_params = default_params
        else:
            if not isinstance(network_params, dict):
                raise ValueError("network_params must be a dictionary")
            self.network_params = {**default_params,** network_params}

        # 生成网络邻接矩阵
        self.adj_matrix = self._generate_network()

        if PI is None:
            PI = np.empty((len(V), len(B), len(X), 2), dtype=object)
            for i in range(len(V)):
                for s in range(len(B)):
                    rank_list = np.random.permutation(len(X)) + 1
                    num_ones = np.random.randint(0, len(X) + 1)
                    approval_list = np.zeros(len(X), dtype=int).tolist()
                    for k in range(num_ones):
                        approval_list[np.argmax(rank_list == k + 1)] = 1
                    for k in range(len(X)):
                        PI[i, s, k] = (rank_list[k], approval_list[k])
        self.PI = PI

        # 检查PI形状（保持不变）
        if PI.shape != (len(V), len(B), len(X), 2):
            raise ValueError("The shape of PI does not match the dimensions of V, B, and X.")
        for i in range(len(V)):
            for s in range(len(B)):
                if len(PI[i, s]) != len(X):
                    raise ValueError(f"PI[{i}, {s}] does not match the length of X.")

        self.max_history = max_history
        self.total = []
        self.connect_time()

        # logging.info(f"Initializing Preference_Approval with {len(V)} individuals, {len(B)} attributes, and {len(X)} alternatives.")
        # logging.info(f"Initial PI shape: {PI.shape}")

    def self_copy(self):
        """
        Creates a copy of the current Preference_Approval instance.
        This is useful for creating a new instance with the same state.
        """
        new_instance = Preference_Approval(self.V, self.B, self.X, self.PI.copy(), self.max_history)
        return new_instance

    def get_PI_now(self) -> np.ndarray:
        """
        Returns the current state of PI.
        """
        return self.PI

    def get_connect_PI(self) -> list:
        """
        Returns the history of PI.
        """
        return self.total

    def connect_time(self) -> None:
        """
        Connects the current state of PI to the history.
        Optimized to reduce memory usage by only storing necessary information.
        """
        # Only store the essential information needed for visualization
        history_entry = {
            'ranks': self.PI[:, :, :, 0].copy(),
            'approvals': self.PI[:, :, :, 1].copy()
        }
        self.total.append(history_entry)
        if len(self.total) > self.max_history:
            self.total.pop(0)  # Remove the oldest history

    def distance_compute(self, i: int, j: int, s: int, alpha: float = 0.8, beta: float = 0.2) -> float:
        """
        Computes the distance between two individuals i and j in attribute s.
        The distance is a weighted sum of the differences in ranks and approvals.
        Optimized to reduce memory usage.
        """
        # Direct array operations without intermediate lists
        pi_i_ranks = self.PI[i, s, :, 0]
        pi_j_ranks = self.PI[j, s, :, 0]
        pi_i_approvals = self.PI[i, s, :, 1]
        pi_j_approvals = self.PI[j, s, :, 1]

        axiomatic_distance = alpha * np.sum(np.abs(pi_i_ranks - pi_j_ranks))
        axiomatic_distance += beta * np.sum(np.abs(pi_i_approvals - pi_j_approvals))

        # logging.info(f"Distance between individual {i} and {j} in attribute {s}: {axiomatic_distance}")
        return axiomatic_distance

    def _max_axiomatic_distance(self, alpha: float, beta: float) -> float:
        """
        在给定 alpha, beta 下, 计算单个属性上的最大公理距离.
        用于对 distance_compute 的结果做归一化.
        """
        m = self.m  # 备选方案个数

        # 排序部分的最大距离 d_R^max
        if m % 2 == 0:
            dR_max = (m * m) / 2.0
        else:
            dR_max = (m * m - 1) / 2.0

        # 批准部分最大差: 每个方案最大差 1, 一共 m 个方案
        dA_max = m

        return alpha * dR_max + beta * dA_max

    """
    def bound_confidence(self, i: int, s: int, eps: float = 0.3, alpha: float = 0.8, beta: float = 0.2) -> list:
        ""
        Computes the confidence set for individual i in attribute s.
        The confidence set is a list of individuals whose distance from i is within a certain threshold.
        Optimized to reduce memory usage.
        ""
        mod = len(self.X) * (len(self.X) - 1)
        # Use list comprehension with direct distance computation
        confidence_set = [j for j in range(len(self.V)) 
                         if self.distance_compute(i, j, s, alpha=alpha, beta=beta) / mod <= eps]
        # logging.info(f"Confidence set for individual {i} in attribute {s}: {confidence_set}")
        return confidence_set
    """
    
    def bound_confidence(self, i: int, s: int, eps: float = 0.3, alpha: float = 0.8, beta: float = 0.2) -> list:
        """计算个体i在属性s上的置信集，仅包含网络中直接连接的个体（包括自身）"""
        mod = self._max_axiomatic_distance(alpha, beta)
        connected_nodes = [j for j in range(self.n) if self.adj_matrix[i][j] == 1 or j == i]
        confidence_set = [j for j in connected_nodes 
                         if self.distance_compute(i, j, s, alpha=alpha, beta=beta) / mod <= eps]
        return confidence_set

    def R_evolution(self, i: int, s: int, confidence_set: list) -> list:
        """
        Computes the rank evolution for individual i in attribute s.
        The rank evolution is based on the average ranks of the individuals in the confidence set.
        Optimized to reduce memory usage.
        """
        if not confidence_set:
            # logging.info(f"No confidence set for individual {i} in attribute {s}.")
            return self.PI[i, s, :, 0]

        # Direct array operations without intermediate lists
        addrank = np.sum(self.PI[confidence_set, s, :, 0], axis=0)
        mess_rank = addrank / len(confidence_set)
        rank_list = sort_rank(mess=mess_rank.tolist(), initlist=self.PI[i, s, :, 0].tolist())
        # logging.info(f"Rank evolution for individual {i} in attribute {s}: {rank_list}")
        return rank_list

    def A_evolution(self, i: int, s: int, confidence_set: list) -> list:
        """
        Computes the approval evolution for individual i in attribute s.
        The approval evolution is based on the average approvals of the individuals in the confidence set.
        Optimized to reduce memory usage.
        """
        if not confidence_set:
            # logging.info(f"No confidence set for attribute {s}. Returning all zeros for approval.")
            return self.PI[i, s, :, 1]

        # Direct array operations without intermediate lists
        addapp = np.sum(self.PI[confidence_set, s, :, 1], axis=0)
        mess = addapp / len(confidence_set)
        approval_list = np.where(mess > 0.5, 1, 0).astype(int)
        # logging.info(f"Approval evolution for attribute {s}: {approval_list}")
        return approval_list

    def PI_evolution(self, check=False) -> None:
        """
        Evolves the preference-approval information (PI) for all individuals and attributes at this time.
        The evolution is based on the confidence sets and the rank/approval evolution functions.
        Optimized to reduce memory usage.
        """
        new_PI = np.zeros((len(self.V), len(self.B), len(self.X), 2), dtype=object)

        for i in range(len(self.V)):
            for s in range(len(self.B)):
                confidence_set = self.bound_confidence(i, s)
                rank_list = self.R_evolution(i, s, confidence_set)
                approval_list = self.A_evolution(i, s, confidence_set)

                new_PI[i, s, :, 0] = rank_list
                new_PI[i, s, :, 1] = approval_list

        self.PI = new_PI
        self.connect_time()
        # logging.info(f"PI evolution completed. New PI shape: {self.PI.shape}")

        if check:
            self.check_in()

    def Params_analysis_evolution(self, eps=0.3, alpha=0.8, beta=0.2, check=False) -> None:
        """
        To do params analysis, we need to evolve the preference-approval information (PI) for all individuals and attributes at this time.
        Evolves the preference-approval information (PI) for all individuals and attributes at this time.
        The evolution is based on the confidence sets and the rank/approval evolution functions.
        Optimized to reduce memory usage.
        """
        new_PI = np.zeros((len(self.V), len(self.B), len(self.X), 2), dtype=object)

        for i in range(len(self.V)):
            for s in range(len(self.B)):
                confidence_set = self.bound_confidence(i, s, eps=eps, alpha=alpha, beta=beta)
                rank_list = self.R_evolution(i, s, confidence_set)
                approval_list = self.A_evolution(i, s, confidence_set)

                new_PI[i, s, :, 0] = rank_list
                new_PI[i, s, :, 1] = approval_list

        self.PI = new_PI
        self.connect_time()
        # logging.info(f"PI evolution completed. New PI shape: {self.PI.shape}")

        if check:
            self.check_in()

    def check_in(self):
        """
        Checks the current state of PI and logs it.
        Optimized to reduce memory usage.
        """
        # logging.info("Current PI state checked.")

    def _generate_network(self):
        """根据网络类型生成邻接矩阵，返回转置后的数组"""
        n = self.n
        if n < 2:
            return np.zeros((n, n), dtype=int)  # 单个节点无连接

        if self.network_type == 'complete':
            # 全连接网络（默认，与原有逻辑一致）
            adj_matrix = np.ones((n, n), dtype=int) - np.eye(n, dtype=int)  # 对角线为0（自身不连接）

        elif self.network_type == 'er':
            # ER随机网络：n个节点，连接概率p
            p = self.network_params['er']
            G = nx.erdos_renyi_graph(n, p, seed=1)
            adj_matrix = np.array(nx.adjacency_matrix(G).todense())

        elif self.network_type == 'ba':
            # BA无标度网络：n个节点，每次新增m条边
            m = self.network_params['ba']
            G = nx.barabasi_albert_graph(n, m, seed=1)
            adj_matrix = np.array(nx.adjacency_matrix(G).todense())

        elif self.network_type == 'ws':
            # 小世界网络（Watts-Strogatz）：n个节点，每个节点连接k个近邻，重连概率p
            k, p = self.network_params['ws']
            G = nx.watts_strogatz_graph(n, k, p, seed=1)
            adj_matrix = np.array(nx.adjacency_matrix(G).todense())

        else:
            raise ValueError(f"不支持的网络类型: {self.network_type}")

        # 转置为数组格式（确保与原有代码兼容）
        return np.transpose(adj_matrix)


def PI_evolution_individuals(W: list, PI: np.ndarray, s: int):
    """
    Computes the rank and approval evolution for a specific attribute s based on the weights W.
    The rank and approval are computed as weighted sums of the ranks and approvals of the individuals.
    """
    tmp_r = PI[:, s, :, 0]
    tmp_a = PI[:, s, :, 1]
    rank_k = np.sum(np.array(W)[:, np.newaxis] * tmp_r, axis=0)
    approval_k = np.sum(np.array(W)[:, np.newaxis] * tmp_a, axis=0)
    approval_list = np.where(approval_k > 0.5, 1, 0).astype(int).tolist()
    tmp = np.argmax(W)
    rank_list = sort_rank(mess=rank_k.tolist(), initlist=PI[tmp, s, :, 0].tolist())
    # logging.info(f"Individual PI evolution for attribute {s}: Rank {rank_list}, Approval {approval_list}")
    return rank_list, approval_list


def aggregation(W: list, PI: np.ndarray):
    """
    Aggregates the preference-approval information (PI) for all individuals and attributes based on the weights W.
    The aggregation is done by computing the weighted sums of the ranks and approvals for each attribute.
    """
    PI_a = np.empty(PI.shape[1], dtype=object)
    for s in range(PI.shape[1]):
        PI_a[s] = PI_evolution_individuals(W, PI, s)
    # logging.info(f"Aggregation completed. Aggregated PI shape: {PI_a.shape}. \n Aggregated PI: {PI_a}")
    return PI_a


def PI_evolution_attributes(U: list, PI_a: np.ndarray):
    """
    Computes the rank and approval evolution for all attributes based on the weights U.
    The rank and approval are computed as weighted sums of the ranks and approvals of the attributes.
    """
    tmp_r = np.array([x[0] for x in PI_a])
    tmp_a = np.array([x[1] for x in PI_a])
    rank_k = np.sum(np.array(U)[:, np.newaxis] * tmp_r, axis=0)
    approval_k = np.sum(np.array(U)[:, np.newaxis] * tmp_a, axis=0)
    approval_list = (approval_k > 0.5).astype(int).tolist()
    tmp = np.argmax(U)
    rank_list = sort_rank(mess=rank_k, initlist=PI_a[tmp][0])
    result = [(rank_list, approval_list)]
    # logging.info(f"Attribute PI evolution completed: {result}")
    return result


def sort_rank(mess: list, initlist: list) -> list:
    """
    Sorts the ranks based on the given mess and initial list.
    The sorting is done in a way that maintains the relative order of the ranks.
    """
    if len(mess) != len(initlist):
        raise ValueError("The length of mess and initlist must be the same.")
    combined = np.array([(i, m, initlist[i]) for i, m in enumerate(mess)])
    sorted_indices = np.lexsort((combined[:, 2], combined[:, 1]))
    rank_list = np.zeros(len(mess), dtype=int)
    for rank, index in enumerate(sorted_indices, start=1):
        rank_list[index] = rank

    return rank_list.tolist()


import random as rd


def dataset(PI):
    n, p, m, _ = PI.shape
    rd.seed()
    v = list(range(0, n))
    b = list(range(0, p))
    x = list(range(0, m))
    for i in range(n):
        for s in range(p):
            rank_list = np.random.permutation(m) + 1
            num_ones = np.random.randint(1, m)
            approval_list = np.zeros(m, dtype=int).tolist()  # Initialize approval list with zeros
            for k in range(num_ones):
                approval_list[np.argmax(rank_list == k + 1)] = 1
            for k in range(m):
                PI[i, s, k] = (rank_list[k], approval_list[k])
    # logging.info(f"Dataset generated. PI shape: {PI.shape}")
    return PI, v, b, x
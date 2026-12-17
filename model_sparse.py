import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GENConv
from torch_geometric.utils import degree, scatter, softmax
torch.manual_seed(0)


class WeightedGENConv(GENConv):
    """GENConv whose messages are scaled by a per-edge weight.

    NeuralSparse needs the (continuous) edge weights produced by the
    Gumbel-Softmax sampler to take part in message passing, otherwise no
    gradient reaches the sparsification network.
    """

    def forward(self, x, edge_index, edge_attr=None, edge_weight=None, size=None):
        self._edge_weight = edge_weight
        try:
            return super().forward(x, edge_index, edge_attr, size)
        finally:
            self._edge_weight = None

    def message(self, x_j, edge_attr):
        msg = super().message(x_j, edge_attr)
        if getattr(self, '_edge_weight', None) is not None:
            msg = msg * self._edge_weight.view(-1, 1)
        return msg


# Define a Graph Convolutional Network (GCN) using GENConv layers
class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, edge_dim):
        super().__init__()
        self.conv1 = WeightedGENConv(in_channels, hidden_channels, edge_dim=edge_dim)
        self.conv2 = WeightedGENConv(hidden_channels, out_channels, edge_dim=edge_dim)

    def forward(self, x, edge_index, edge_attr=None, edge_weight=None):
        x = self.conv1(x, edge_index, edge_attr, edge_weight)  # First convolution
        x = F.relu(x)  # Apply ReLU activation
        x = self.conv2(x, edge_index, edge_attr, edge_weight)  # Second convolution
        return x


# Define a GumbelGCN (NeuralSparse) for node classification
class GumbelGCN(nn.Module):
    def __init__(self, input_dim, output_dim, edge_feature_dim, k, device, hidden1=16, hidden2=16, temperature=1.0):
        """
        GumbelGCN (NeuralSparse) for node classification.

        Args:
        - input_dim (int): Node feature size.
        - output_dim (int): Number of classes.
        - edge_feature_dim (int): Edge feature dimension.
        - k (int): Number of edges kept per node.
        - hidden1, hidden2 (int): Hidden layer sizes.
        - temperature (float): Gumbel-Softmax temperature.
        """
        super(GumbelGCN, self).__init__()

        self.k = k
        self.temperature = temperature
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.edge_feature_dim = edge_feature_dim
        self.device = device

        # Sparsification network: scores edge (u, v) from [x_u, x_v, e_uv].
        # A hidden layer is needed: with a single linear layer the x_u term is
        # constant within u's neighbourhood and cancels out in the softmax.
        self.MLP = nn.Sequential(
            nn.Linear(edge_feature_dim + 2 * input_dim, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, 1),
        )

        # GCN layers
        self.conv = GCN(input_dim, hidden1, hidden2, edge_feature_dim)

        # Fully connected output layer
        self.fc = nn.Linear(hidden2, output_dim)

    def sample_gumbel(self, shape, device):
        """Samples from a standard Gumbel distribution."""
        return -torch.empty(shape, device=device).exponential_().log()

    @staticmethod
    def topk_per_node(score, index, num_nodes, k):
        """Boolean mask selecting, for every node, the k edges with the highest score."""
        num_edges = score.numel()
        # Sort by score, then (stably) by node, so every node's edges are
        # contiguous and in descending score order.
        perm = torch.argsort(score, descending=True)
        perm = perm[torch.argsort(index[perm], stable=True)]
        deg = degree(index, num_nodes, dtype=torch.long)
        start = torch.cumsum(deg, 0) - deg
        rank = torch.arange(num_edges, device=score.device) - start[index[perm]]
        mask = torch.zeros(num_edges, dtype=torch.bool, device=score.device)
        mask[perm[rank < k]] = True
        return mask

    def sparsify(self, num_nodes, edge_index, edge_attr, x, training=True):
        """
        Returns the sparsified edge_index, edge_attr and edge weights.

        Each node keeps (at most) k incoming edges. Messages flow
        edge_index[0] -> edge_index[1], so the neighbourhood of node u is the
        set of edges whose target is u.
        """
        src, dst = edge_index
        feats = torch.cat([x[dst], x[src], edge_attr], dim=-1)
        # Unnormalised log-probabilities z_{u,v}; pi_{u,.} = softmax over u's neighbours.
        logits = self.MLP(feats).squeeze(-1)

        if training:
            # Sample k edges per node *without replacement* (paper, Sec. 4), each
            # as a relaxed one-hot Gumbel-Softmax vector over u's neighbourhood:
            #   x_{u,v} = softmax((log pi_{u,v} + g_v) / tau)
            # softmax((log pi + g) / tau) == softmax((logits + g) / tau) within a
            # neighbourhood, because the normaliser of pi cancels.
            # Successive argmaxes of the same perturbed logits, with already
            # chosen edges masked out, are exactly k draws without replacement.
            perturbed = logits + self.sample_gumbel(logits.shape, logits.device)
            keep = torch.zeros_like(logits, dtype=torch.bool)
            weight = torch.zeros_like(logits)
            for _ in range(self.k):
                # Finite mask (not -inf) so exhausted neighbourhoods give no NaNs.
                masked = perturbed.masked_fill(keep, -1e9)
                y = softmax(masked / self.temperature, dst, num_nodes=num_nodes)
                weight = weight + y
                y_max = scatter(y, dst, dim=0, dim_size=num_nodes, reduce='max')
                keep = keep | (y == y_max[dst])
            # Edge weight = sum of the k relaxed one-hot samples (capped at 1).
            weight = weight.clamp(max=1.0)
        else:
            # Deterministic sparsification at inference: top-k edges by pi.
            keep = self.topk_per_node(logits, dst, num_nodes, self.k)
            weight = torch.ones_like(logits)

        # Nodes with at most k neighbours keep all of them.
        deg = degree(dst, num_nodes, dtype=torch.long)
        small = deg[dst] <= self.k
        keep = keep | small
        weight = torch.where(small, torch.ones_like(weight), weight)

        return edge_index[:, keep], edge_attr[keep], weight[keep]

    def forward(self, num_nodes, edge_index, edge_attr, x, node_mask, training=True):
        """
        Forward pass for GumbelGCN.

        Args:
        - num_nodes (int): Number of nodes.
        - edge_index (Tensor): Edge indices.
        - edge_attr (Tensor): Edge attributes.
        - x (Tensor): Node features.
        - node_mask (Tensor): Node mask.
        - training (bool): Training mode.
        """
        new_edge_index, new_edge_attr, edge_weight = self.sparsify(num_nodes, edge_index, edge_attr, x, training=training)

        # Apply GCN layers on the sparsified graph
        x = self.conv(x, new_edge_index, new_edge_attr, edge_weight)
        x = F.relu(x)
        x = self.fc(x)
        x = x[node_mask != 0]

        return x

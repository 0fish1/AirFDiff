import numpy as np
import torch
from torch import nn
from torch.nn import Linear, Sequential, Sigmoid


class GraphGNN(nn.Module):
    def __init__(
        self,
        device,
        edge_index,
        edge_attr,
        in_dim,
        out_dim,
    ):
        super().__init__()
        self.device = device

        edge_index_tensor = torch.as_tensor(edge_index, dtype=torch.long)
        edge_attr_tensor = torch.as_tensor(np.float32(edge_attr))
        edge_attr_norm = (edge_attr_tensor - edge_attr_tensor.mean(dim=0)) / edge_attr_tensor.std(dim=0)

        self.register_buffer('edge_index', edge_index_tensor)
        self.register_buffer('edge_attr', edge_attr_tensor)
        self.register_buffer('edge_attr_norm', edge_attr_norm)

        edge_attr_dim = edge_attr_norm.shape[1]

        e_h = 32
        e_out = out_dim
        n_out = out_dim
        self.edge_mlp = Sequential(
            Linear(in_dim * 2 + edge_attr_dim + 1, e_h),
            Sigmoid(),
            Linear(e_h, e_out),
            Sigmoid(),
        )
        self.node_mlp = Sequential(
            Linear(e_out, n_out),
            Sigmoid(),
        )

    def forward(self, x):
        edge_src, edge_target = self.edge_index
        node_src = x[:, edge_src]
        node_target = x[:, edge_target]

        edge_weight = torch.ones(node_src.shape[:2], device=x.device, dtype=x.dtype)
        edge_attr_norm = self.edge_attr_norm[None, :, :].expand(node_src.size(0), -1, -1)

        out = torch.cat([node_src, node_target, edge_attr_norm, edge_weight[:, :, None]], dim=-1)
        out = self.edge_mlp(out)

        num_nodes = x.size(1)
        out_add = torch.zeros(x.size(0), num_nodes, out.size(-1), device=x.device, dtype=out.dtype)
        out_add.index_add_(1, edge_target, out)
        out_sub = torch.zeros(x.size(0), num_nodes, out.size(-1), device=x.device, dtype=out.dtype)
        out_sub.index_add_(1, edge_src, out.neg())
        out = out_add + out_sub
        return self.node_mlp(out)


class GRUCell(nn.Module):
    def __init__(self, input_size, hidden_size, bias=True):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.bias = bias
        self.x2h = nn.Linear(input_size, 3 * hidden_size, bias=bias)
        self.h2h = nn.Linear(hidden_size, 3 * hidden_size, bias=bias)
        self.reset_parameters()

    def reset_parameters(self):
        std = 1.0 / np.sqrt(self.hidden_size)
        for parameter in self.parameters():
            parameter.data.uniform_(-std, std)

    def forward(self, x, hidden):
        x = x.view(-1, x.size(-1))
        gate_x = self.x2h(x)
        gate_h = self.h2h(hidden)

        i_r, i_i, i_n = gate_x.chunk(3, 1)
        h_r, h_i, h_n = gate_h.chunk(3, 1)

        resetgate = torch.sigmoid(i_r + h_r)
        inputgate = torch.sigmoid(i_i + h_i)
        newgate = torch.tanh(i_n + (resetgate * h_n))
        return newgate + inputgate * (hidden - newgate)


class DualStreamEncoder(nn.Module):
    def __init__(
        self,
        hist_len,
        in_dim,
        hid_dim,
        gnn_out,
        city_num,
        device,
        edge_index,
        edge_attr,
    ):
        super().__init__()
        self.device = device
        self.hist_len = hist_len
        self.city_num = city_num
        self.hid_dim = hid_dim
        self.graph_gnns = nn.ModuleList(
            [
                GraphGNN(device, edge_index, edge_attr, in_dim, gnn_out),
                GraphGNN(device, edge_index, edge_attr, in_dim, gnn_out),
            ]
        )
        self.gru_cells = nn.ModuleList(
            [
                GRUCell(in_dim + gnn_out, hid_dim),
                GRUCell(in_dim + gnn_out, hid_dim),
            ]
        )

    def _branch_modules(self, branch_idx):
        return self.graph_gnns[branch_idx], self.gru_cells[branch_idx]

    def _encode_branch_step(self, branch_input, feature_t, hidden_state, graph_gnn, gru_cell):
        x_branch = torch.cat([branch_input.unsqueeze(-1), feature_t], dim=-1)
        x_branch_gnn = graph_gnn(x_branch)
        x_branch_flat = torch.cat([x_branch, x_branch_gnn], dim=-1).reshape(branch_input.size(0) * self.city_num, -1)
        return gru_cell(x_branch_flat, hidden_state)

    def forward(self, pm25_low_hist, pm25_high_hist, feature):
        batch_size = pm25_low_hist.size(0)
        branch_histories = torch.stack([pm25_low_hist, pm25_high_hist], dim=1)
        hidden_states = [
            torch.zeros(batch_size * self.city_num, self.hid_dim, device=self.device),
            torch.zeros(batch_size * self.city_num, self.hid_dim, device=self.device),
        ]

        for step in range(self.hist_len):
            feature_t = feature[:, step]
            for branch_idx in range(2):
                graph_gnn, gru_cell = self._branch_modules(branch_idx)
                hidden_states[branch_idx] = self._encode_branch_step(
                    branch_histories[:, branch_idx, step],
                    feature_t,
                    hidden_states[branch_idx],
                    graph_gnn,
                    gru_cell,
                )

        h_periodic = hidden_states[0].view(batch_size, self.city_num, self.hid_dim)
        h_sudden = hidden_states[1].view(batch_size, self.city_num, self.hid_dim)
        return h_periodic, h_sudden

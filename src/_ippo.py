"""Independent PPO (IPPO) for the CAV lane-change task -- the policy-gradient analog of IQL.
Each agent is an independent actor-critic (per-agent CNN-GRU trunk, policy + value heads, critic on
LOCAL obs). On-policy: collect M episodes, compute GAE, run K PPO epochs, discard. select_action keeps
the (obs, hidden, explore) -> (action, hidden) signature so the simulator needs NO changes; it samples
from a masked Categorical during collection and argmaxes at eval. Old log-probs/values are recomputed at
update start with the collection-time parameters (exact for on-policy)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class AgentACGRU(nn.Module):
    """Actor-critic per-agent net (mirrors AgentCNNGRU's trunk) with policy-logits + value heads."""
    def __init__(self, local_channels, ego_dim, remote_dim, n_actions=3,
                 cnn_out_dim=128, fusion_dim=128, gru_hidden_dim=128):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(local_channels, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
            nn.Linear(64, cnn_out_dim), nn.ReLU(),
        )
        self.fc_fusion = nn.Linear(cnn_out_dim + ego_dim + remote_dim, fusion_dim)
        self.gru = nn.GRU(fusion_dim, gru_hidden_dim, batch_first=True)
        self.pi_head = nn.Linear(gru_hidden_dim, n_actions)
        self.v_head = nn.Linear(gru_hidden_dim, 1)
        self.gru_hidden_dim = gru_hidden_dim
        self.n_actions = n_actions

    def init_hidden(self, batch_size, device):
        return torch.zeros(1, batch_size, self.gru_hidden_dim, device=device)

    def forward(self, local_grid, ego_vec, remote_vec, hidden=None):
        B, T, C, L, W = local_grid.shape
        x = self.cnn(local_grid.reshape(B * T, C, L, W)).view(B, T, -1)
        fused = F.relu(self.fc_fusion(torch.cat([x, ego_vec, remote_vec], dim=-1)))
        if hidden is None:
            hidden = self.init_hidden(B, fused.device)
        gru_out, hidden = self.gru(fused, hidden)
        logits = self.pi_head(gru_out)               # [B,T,A]
        value = self.v_head(gru_out).squeeze(-1)     # [B,T]
        return logits, value, hidden


class IPPOAgent:
    def __init__(self, net, n_agents, device, gamma=0.99, lam=0.95, clip=0.2, lr=3e-4,
                 epochs=4, ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5, seq_len=10):
        self.net = net.to(device)
        self.agent_net = self.net          # alias so eval loaders (ckpt["agent_net"]) work unchanged
        self.epsilon = 0.0                 # eval/sim compatibility (unused by PPO)
        self.n_agents = n_agents
        self.device = device
        self.gamma, self.lam, self.clip = gamma, lam, clip
        self.epochs, self.ent_coef, self.vf_coef = epochs, ent_coef, vf_coef
        self.max_grad_norm = max_grad_norm
        self.seq_len = seq_len                       # for simulator compatibility
        self.opt = torch.optim.Adam(net.parameters(), lr=lr)
        self.action_map_index = {-1: 0, 0: 1, 1: 2}  # sim delta -> action index

    # ---- single-step act path called by the simulator (sampling at collection, argmax at eval) ----
    def select_action(self, obs, hidden=None, explore=True):
        lg = torch.tensor(obs["local_grid"], dtype=torch.float32, device=self.device).unsqueeze(0).unsqueeze(0)
        ev = torch.tensor(obs["ego"], dtype=torch.float32, device=self.device).unsqueeze(0).unsqueeze(0)
        rv = torch.tensor(obs["remote"], dtype=torch.float32, device=self.device).unsqueeze(0).unsqueeze(0)
        am = torch.tensor(obs["action_mask"], dtype=torch.bool, device=self.device)
        with torch.no_grad():
            logits, _, hidden = self.net(lg, ev, rv, hidden)
            logits = logits[0, -1].masked_fill(~am, -1e9)
            if explore:
                action = int(torch.distributions.Categorical(logits=logits).sample().item())
            else:
                action = int(torch.argmax(logits).item())
        return action, hidden

    # ---- batched forward over [B,T,N] padded episodes: per-agent logits/value sequences ----
    def _forward_agents(self, local, ego, remote):
        # local [B,T,N,C,L,W]; ego [B,T,N,De]; remote [B,T,N,Dr]
        B, T, N = local.shape[:3]
        logits_l, value_l = [], []
        for n in range(N):
            lg, vl, _ = self.net(local[:, :, n], ego[:, :, n], remote[:, :, n])
            logits_l.append(lg); value_l.append(vl)
        logits = torch.stack(logits_l, dim=2)        # [B,T,N,A]
        value = torch.stack(value_l, dim=2)          # [B,T,N]
        return logits, value

    def _gae(self, reward, value, done, amask):
        # reward [B,T] (shared), value [B,T,N], done [B,T] (1 at terminal), amask [B,T,N]
        B, T, N = value.shape
        adv = torch.zeros_like(value)
        last = torch.zeros(B, N, device=value.device)
        r = reward.unsqueeze(-1).expand(B, T, N)
        nonterm = (1.0 - done).unsqueeze(-1)
        for t in reversed(range(T)):
            v_next = value[:, t + 1] if t + 1 < T else torch.zeros(B, N, device=value.device)
            delta = r[:, t] + self.gamma * v_next * nonterm[:, t] - value[:, t]
            last = delta + self.gamma * self.lam * nonterm[:, t] * last
            adv[:, t] = last
        ret = adv + value
        return adv, ret

    def update(self, batch):
        """batch: dict of padded tensors (numpy) -> local[B,T,N,C,L,W], ego, remote, amask[B,T,N,A],
        action[B,T,N] (index), reward[B,T], agent_mask[B,T,N], time_mask[B,T], done[B,T]."""
        to = lambda a, dt=torch.float32: torch.tensor(a, dtype=dt, device=self.device)
        local = to(batch["local"]); ego = to(batch["ego"]); remote = to(batch["remote"])
        amask = to(batch["amask"], torch.bool)
        action = to(batch["action"], torch.long)
        reward = to(batch["reward"]); agent_mask = to(batch["agent_mask"])
        time_mask = to(batch["time_mask"]); done = to(batch["done"])
        w = (agent_mask * time_mask.unsqueeze(-1))   # [B,T,N] valid weights

        # old policy log-probs + values (collection-time params)
        with torch.no_grad():
            logits, value = self._forward_agents(local, ego, remote)
            logits = logits.masked_fill(~amask, -1e9)
            logp_all = F.log_softmax(logits, dim=-1)
            old_logp = logp_all.gather(-1, action.unsqueeze(-1)).squeeze(-1)   # [B,T,N]
            adv, ret = self._gae(reward, value, done, agent_mask)
            adv_w = adv[w > 0]
            adv = (adv - adv_w.mean()) / (adv_w.std() + 1e-8)

        stats = {"pi": 0.0, "vf": 0.0, "ent": 0.0}
        for _ in range(self.epochs):
            logits, value = self._forward_agents(local, ego, remote)
            logits = logits.masked_fill(~amask, -1e9)
            logp_all = F.log_softmax(logits, dim=-1)
            logp = logp_all.gather(-1, action.unsqueeze(-1)).squeeze(-1)       # [B,T,N]
            entropy = -(logp_all.exp() * logp_all).sum(-1)                     # [B,T,N]
            ratio = torch.exp(logp - old_logp)
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * adv
            pi_loss = -(torch.min(surr1, surr2) * w).sum() / w.sum().clamp(min=1)
            vf_loss = (((value - ret) ** 2) * w).sum() / w.sum().clamp(min=1)
            ent_loss = (entropy * w).sum() / w.sum().clamp(min=1)
            loss = pi_loss + self.vf_coef * vf_loss - self.ent_coef * ent_loss
            self.opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
            self.opt.step()
            stats["pi"] += pi_loss.item(); stats["vf"] += vf_loss.item(); stats["ent"] += ent_loss.item()
        for k in stats:
            stats[k] /= self.epochs
        return stats

    # checkpoint compat with eval loaders that read ckpt["agent_net"]
    def save(self, path):
        torch.save({"agent_net": self.net.state_dict()}, path)

    def load(self, path):
        ck = torch.load(path, map_location=self.device)
        self.net.load_state_dict(ck["agent_net"])

import torch
import torch.nn as nn
from world_model import worldModel

class Policy(nn.Module):
    def __init__(self,state_dim,xi_dim,action_dim,hidden = 256):
        super(Policy,self).__init__()
        self.action_head = nn.Sequential(
            nn.Linear(state_dim+xi_dim,128),
            nn.ReLU(),
            nn.Linear(128,128),
            nn.ReLU(),
            nn.Linear(128,action_dim)
        )
    def forward(self,s,xi):
        x = torch.cat((s,xi),dim=-1)
        return torch.tanh(self.action_head(x))

        
    def rollout(self,s_0,xi,world_model,k = 8, gamma=0.99):
        returns = torch.zeros(s_0.shape[0],1)
        s_t = s_0
        s_list,a_list,r_list,obs_list,d_list = [],[],[],[],[] 
        for t in range(k):  
            a_t = self(s_t,xi)
            s_next,r,obs,d_logit = world_model.predict_step(s_t,a_t,xi)
            s_list.append(s_next)
            a_list .append(a_t)
            r_list.append(r)
            obs_list.append(obs)
            d_list.append(d_logit)
            s_t = s_next
            returns = returns +(gamma**t)*r
        return torch.stack(s_list,dim = 1),torch.stack(a_list,dim = 1),torch.stack(r_list,dim = 1),torch.stack(obs_list,dim=1),torch.stack(d_list,dim = 1),returns


if __name__ == "__main__":
    torch.manual_seed(0)#固定随机种子
    B = 4
    state_dim,action_dim,xi_dim,obs_dim = 32,8,16,64
    s_0 = torch.randn(B,state_dim) #randn(形状)造标准正态随机张量
    xi = torch.randn(B,xi_dim)

    policy = Policy(state_dim,xi_dim,action_dim)
    wm = worldModel(state_dim,action_dim,xi_dim,obs_dim)

    s_seq,a_seq,r_seq,obs_seq,d_seq,returns = policy.rollout(s_0,xi,wm,k=8)

    loss = -returns.mean()
    loss.backward()

    for name, p in policy.named_parameters():
        if p.grad is None:
            print(name, "grad is None ❌ 计算图断了")
        else:
            print(name, "grad abs mean =", p.grad.abs().mean().item())
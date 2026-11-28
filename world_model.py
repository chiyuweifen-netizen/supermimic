import torch
import torch.nn as nn
import torch.nn.functional as F

class worldModel(nn.Module):
    def __init__(self,state_dim, action_dim, xi_dim, obs_dim):
        super(worldModel,self).__init__()
        self.dynamics = nn.Sequential(   #dynamics:动力学
            nn.Linear(state_dim+action_dim+xi_dim,2048),
            nn.ReLU(),
            nn.Linear(2048,2048),
            nn.ReLU(),
            nn.Linear(2048,state_dim)
        )
        self.reward_head = nn.Sequential(
            nn.Linear(state_dim+action_dim,256),
            nn.ReLU(),
            nn.Linear(256,256),
            nn.ReLU(),
            nn.Linear(256,1)
        )
        self.obs_head = nn.Sequential(
            nn.Linear(state_dim+xi_dim,256),
            nn.ReLU(),
            nn.Linear(256,256),
            nn.ReLU(),
            nn.Linear(256,obs_dim)
        )
        self.done_head = nn.Sequential(
            nn.Linear(state_dim,256),
            nn.ReLU(),
            nn.Linear(256,256),
            nn.ReLU(),
            nn.Linear(256,1)
        )

    def predict_step(self, s,a,xi):
        #拼接输入，dim = -1,代表在最后一个维度拼接
        #2。通过各个头
        s_next = self.dynamics(torch.cat([s,a,xi],dim = -1))
        r = self.reward_head(torch.cat([s,a],dim = -1))
        obs = self.obs_head(torch.cat([s_next,xi],dim = -1))
        d_logit = self.done_head(s_next)
        return s_next,r,obs,d_logit
        
    def forward(self,s_0,actions,xi,k=8):  #forward：前向传播
        #actions的形状是【B,k,action_dim]
        s_list,r_list,obs_list,d_list = [],[],[],[] 
        #同时创建 4 个空的 Python 列表（List）用于存储后面预测的内容
        s_t = s_0  #初始化
        for t in range(k):
            a_t = actions[:,t:t+1,:]  #取出第t步的action
            #调用predict_step
            s_next,r,obs_bar,d_logit = self.predict_step(s_t,a_t,xi)

            s_list.append(s_next)
            r_list.append(r)
            obs_list.append(obs_bar)
            d_list.append(d_logit)

            #把预测出来的状态，当作下一步的输入
            s_t = s_next
        #用torch.stack堆叠并返回，确保形状是[B，k，dim]
        return torch.cat(s_list,dim=1),torch.cat(r_list,dim=1),torch.cat(obs_list,dim=1),torch.cat(d_list,dim=1)
    def compute_loss(self,s_pred,r_pred,obs_pred,d_pred,s_true,r_true,obs_true,d_true):
        #计算状态的均方误差
        loss_s = F.mse_loss(s_pred,s_true)
        #计算奖励的均方误差
        loss_r = F.mse_loss(r_pred,r_true)
        #计算观测的均方误差
        loss_obs = F.mse_loss(obs_pred,obs_true)
        #计算终止信号的二元交叉熵（注意：d_pred是经过sigmoid的logits，d_true是0或1）
        loss_d = F.binary_cross_entropy_with_logits(d_pred,d_true)
        #把四个损失加起来
        total_loss = loss_s + loss_r + loss_obs + loss_d 
        return total_loss
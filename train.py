from buffers import ReplayBuffer,Transition
from world_model import worldModel
from policy import Policy
import torch
import torch.optim as optim
state_dim,action_dim,xi_dim,obs_dim = 32,8,16,64
B = 32
k = 8

buffer = ReplayBuffer(capacity = 1000)
wm = worldModel(state_dim, action_dim, xi_dim, obs_dim)
policy = Policy(state_dim,xi_dim,action_dim)
opt_wm = optim.Adam(wm.parameters(),lr = 1e-3) #定义opt_wm
opt_pi = optim.Adam(policy.parameters(),lr = 1e-3)
num_trans = B*5
for i in range(num_trans):
    t = Transition(
        s = torch.randn(state_dim),
        a = torch.randn(action_dim),
        r = torch.randn(1),
        d = torch.zeros(1),
        xi = torch.randn(xi_dim),
        obs_bar = torch.randn(obs_dim),
        episode_id = i//8
    )
    buffer.push(t)

def train_wm_step():
    batch = buffer.sample_windows(B,k)

    s_0 = batch["s"][:,0:1:]
    xi = batch["xi"][:,0:1,:]
    actions = batch["a"]

    s_pred,r_pred,obs_pred,d_pred = wm(s_0,actions,xi,k)

    s_true = batch["s"]
    r_true = batch["r"]
    obs_true = batch["obs_bar"]
    d_true = batch["d"]

    loss = wm.compute_loss(s_pred,r_pred,obs_pred,d_pred,s_true,r_true,obs_true,d_true)

    opt_wm.zero_grad()
    loss.backward()
    opt_wm.step()


    return loss.item()
def train_pi_step():
    #1.采样
    batch = buffer.sample_windows(B,k)
    #2.截取起点
    s_0 = batch["s"][:,0:1,:]
    xi = batch["xi"][:,0:1,:]
    #3.让策略在世界模型里跑，接住返回值
    print(f"体检报告 -> s_0形状: {s_0.shape}, xi形状: {xi.shape}")
    *_,returns = policy.rollout(s_0,xi,wm,k)

    #4.计算Loss
    loss_pi = -returns.mean()

    #5.清理梯度
    opt_pi.zero_grad()
    opt_wm.zero_grad()

    #6.反向传递与更新pi
    loss_pi.backward()
    opt_pi.step()

    return loss_pi.item()

print("buffer len =", len(buffer))
print("first episode_id =", buffer.queue[0].episode_id)
print("eighth episode_id =", buffer.queue[7].episode_id)
print("ninth episode_id =", buffer.queue[8].episode_id)

print("开始交替训练...")
for i in range(20):
    loss_wm = train_wm_step()
    loss_pi = train_pi_step()
    if i % 5 == 0:  # 每 5 轮打印一次
        print(f"Step {i} | WM Loss: {loss_wm:.4f} | PI Loss: {loss_pi:.4f}")
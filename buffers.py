from dataclasses import dataclass
from typing import Union
from collections import deque
import torch
import random


#定义Transition
#包含字段：s, a, r, d, obs_bar, xi, episode_id。
#（你可以先用 numpy 或者 torch 的 tensor 存，维度用 [state_dim] 等占位）。
@dataclass
class Transition:
    s:torch.Tensor  #state__dim
    a:torch.Tensor  #action_dim
    r:torch.Tensor  #reward
    d:torch.Tensor  #done mask终止信号
    obs_bar:torch.Tensor #无噪声观测
    xi:torch.Tensor  #voice
    episode_id:Union[int,torch.Tensor]  

class ReplayBuffer:
    def __init__(self, capacity):
        self.capacity = capacity
        self.queue =  deque(maxlen = capacity) #初始化一个能装下capacity条数据的缓冲区

    def push(self, transition):
        self.queue.append(transition)

    def __len__(self):
        return len(self.queue)

    def sample_windows(self, batch_size, k=8):
        self.batch_size = batch_size
#1.检查当前bufffer长度是否足够，不够的话抛出异常
        if len(self.queue) <= k:
            raise ValueError("Buffer too small") #raise：主动抛出异常的关键字
        valid_starts =  []
#2.用while循环收集起点，知道收集够batch_szie个
        while len(valid_starts) < batch_size:
            start_idx = random.randint(0, len(self.queue) - k)
#3.检查是否跨界
            if self.queue[start_idx].episode_id == self.queue[start_idx + k - 1].episode_id :
                valid_starts.append(start_idx)    
        #if self.queue[start_idx] == self.queue[start_idx + k - 1]:
         #   break;  #break用法错误，应该在循环中使用
        #else:
            # start_idx = random.randint(0, len(self.queue) - k)
       # self.queue[start_idx]是一个Transition对象，里面全是torch.Tensor。
       # 直接比较两者会触发张量比较，产生一个由布尔值组成的Tensor，if语句无法处理会报错

        batch_data= {}
        for field_name in ["s","a","r","d","obs_bar","xi"]:
            field_windows = []
            
            for start_idx in valid_starts:
               
                for step in range(k):
                    #1.获取单条实例
                    transition = self.queue[start_idx + step]
                    #2.根据字符串field_name获取对应的tensor
                    tensor_val = getattr(transition,field_name)
                    #3.塞进列表
                    field_windows.append(tensor_val)
                    #4.把收集到的batch_size*k个tensor堆叠起来
            batch_data[field_name] = torch.stack(field_windows, dim = 0).view(batch_size,k,-1)
        return batch_data

    
from collections import deque 
import random 

class ReplayMemory:
    def __init__(self, maxlen, seed = None):
        self.memory = deque([], maxlen = maxlen) # initialize the memory 

    def append(self, new_exp): 
        self.memory.append(new_exp) 

    def sample(self, sample_size): # get the random samples 
        return random.sample(self.memory, sample_size)
    
    # To help the len() method 
    def __len__(self):
        return len(self.memory)


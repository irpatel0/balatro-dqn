from collections import deque
import random

class ReplayBuffer:

    def __init__(self, buffer_size, batch_size):

        self.buffer_size = buffer_size
        self.batch_size = batch_size
        self.buffer = deque(maxlen=self.buffer_size)

    def sample_batch(self):
        return random.sample(self.buffer, self.batch_size)

    def add_transition(self, transition):
        self.buffer.append(transition)

    def length(self):
        return len(self.buffer)
    

    
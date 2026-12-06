from collections import deque
import numpy as np
import random
from tianshou.data import SegmentTree

class BaseReplayBuffer:
    def __init__(self, buffer_size, batch_size, n_step, gamma):
        self.buffer_size = buffer_size
        self.batch_size = batch_size
        self.n_step = n_step
        self.gamma = gamma

        self.n_step_buffer = deque(maxlen=self.n_step)

    def build_transition(self):
        local_reward = 0

        #update the total reward
        for step, transition in enumerate(self.n_step_buffer):
            local_reward += transition[2] * (self.gamma ** step)

        #Get the first state and actions, then the final state, available actions, and terminal flag
        first_state, first_action_id = self.n_step_buffer[0][:2]
        last_state, done, last_valid_action_ids = self.n_step_buffer[-1][3:]
        gamma_n = self.gamma ** len(self.n_step_buffer)

        return (first_state, first_action_id, local_reward, last_state, done, last_valid_action_ids, gamma_n)

    def add_transition(self, transition):
        #add the new transition, this also pops the first transition if alr full
        self.n_step_buffer.append(transition)
        done = transition[4]

        #flush the buffer if we get to a terminal state
        if done:
            while self.n_step_buffer:
                self.commit_transition()
                self.n_step_buffer.popleft()
        #if the buffer is full, commit a transition
        elif len(self.n_step_buffer) == self.n_step:
            self.commit_transition()

    def reset(self):
        self.n_step_buffer.clear()

    def update_priorities(self, indices, td_errors):
        pass

class ReplayBuffer(BaseReplayBuffer):
    def __init__(self, buffer_size, batch_size, n_step, gamma):
        super().__init__(buffer_size, batch_size, n_step, gamma)
        self.buffer = deque(maxlen=self.buffer_size)

    def commit_transition(self):
        self.buffer.append(self.build_transition())

    def sample_batch(self, beta=None):
        #sample batch_size transitions, and return identity weights
        transitions = random.sample(self.buffer, self.batch_size)
        weights = np.ones(self.batch_size, dtype=np.float32)
        return transitions, None, weights

    def length(self):
        return len(self.buffer)

class PrioritizedReplayBuffer(BaseReplayBuffer):

    def __init__(self, buffer_size, batch_size, n_step, gamma, alpha, per_eps):

        super().__init__(buffer_size, batch_size, n_step, gamma)

        self.alpha = alpha
        self.per_eps = per_eps

        self.tree = SegmentTree(self.buffer_size)
        self.data = [None] * self.buffer_size
        self.idx = 0
        self.size = 0
        self.max_priority = 1.0

    def commit_transition(self):
        
        #write data to the current buffer slot
        self.data[self.idx] = self.build_transition()
        #set the tree at that buffer slot to max priority so the model will evaluate it 
        #(we have no info on it yet so we want it to be seen)
        self.tree[self.idx] = self.max_priority ** self.alpha
        #Update the slot and wrap around once full
        self.idx = (self.idx + 1) % self.buffer_size
        #update the size of the buffer 
        self.size = min(self.size + 1, self.buffer_size)

    def sample_batch(self, beta):

        #total probabilities
        total = self.tree.reduce()

        #divide into batch_size segments to reduce variance
        segment = total / self.batch_size

        #From each segment, sample a number
        low = np.arange(self.batch_size, dtype=np.float64) * segment
        targets = low + np.random.uniform(0.0, segment, size=self.batch_size)
        targets = np.minimum(targets, np.nextafter(total, 0.0))

        #Get the index of the sampled number
        indices = self.tree.get_prefix_sum_idx(targets)
        indices = np.minimum(indices, self.size - 1)

        #Get the probability of that index being picked
        priorities = self.tree[indices]
        probs = priorities / total

        #Scale the weights based on the current beta and normalize from 0 to 1
        weights = (self.size * probs) ** (-beta)
        weights /= weights.max()

        #pick out the transitions that are assigned to that index
        transitions = [self.data[idx] for idx in indices]

        return transitions, indices, weights.astype(np.float32)

    def update_priorities(self, indices, td_errors):
        #Get how off the expected Q value was from the true Q value and add a small floor
        priorities = np.abs(np.asarray(td_errors, dtype=np.float64)) + self.per_eps
        #sets the max priority to the largest miss in Q-values seen
        #slowly decay max_priority in case we have a one-off high error
        self.max_priority = max(float(priorities.max()), 0.995 * self.max_priority)

        #readjusts the odds of drawing a transition based on the error
        self.tree[indices] = priorities ** self.alpha

    def length(self):
        return self.size
    

    
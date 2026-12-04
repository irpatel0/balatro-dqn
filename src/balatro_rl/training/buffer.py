from collections import deque
import random

class ReplayBuffer:

    def __init__(self, buffer_size, batch_size, n_step, gamma):

        self.buffer_size = buffer_size
        self.batch_size = batch_size
        self.n_step = n_step
        self.gamma = gamma

        self.buffer = deque(maxlen=self.buffer_size)
        self.n_step_buffer = deque(maxlen=self.n_step)

    def commit_transition(self):
        local_reward = 0

        for step, transition in enumerate(self.n_step_buffer):
            local_reward += transition[2] * (self.gamma ** step)

        first_state, first_action_id = self.n_step_buffer[0][:2]
        last_state, done, last_valid_action_ids = self.n_step_buffer[-1][3:]
        gamma_n = self.gamma ** len(self.n_step_buffer)

        self.buffer.append((
            first_state,
            first_action_id,
            local_reward,
            last_state,
            done,
            last_valid_action_ids,
            gamma_n,
        ))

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

    def sample_batch(self):
        return random.sample(self.buffer, self.batch_size)

    def length(self):
        return len(self.buffer)
    

    
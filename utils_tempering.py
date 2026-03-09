import numpy as np
import math
from plot_utils import visualize_state, merge_images
import random

class Ising(object):
    """
    A class for 2D grid-like Ising model. Notice that the class only stores
    model state (the current assignment of random variables); you have to 
    compute the needed potential / conditional probability on your own.
    """
    def __init__(self, dim, Js, Jst):
        """
        Initialize a random instance of 2D grid-like Ising model.
        
        Parameters:
            dim (int): the dimension of the grid 
                       (i.e. the model has dim*dim RVs)
            Js (float): the unary parameter $J_s$ 
            Jst (float): the binary parameter $J_{st}$
        """
        self._dim = dim
        self._Js = Js
        self._Jst = Jst
        self.init_state()

    def init_state(self):
        """
        Initialize the state of the model randomly.
        """ 
        self._state = np.random.randint(0, 2, (self._dim, self._dim))
        self._state = 2 * self._state - 1
    
    @property
    def dim(self):
        return self._dim
    
    @property
    def Js(self):
        return self._Js
    
    @property
    def Jst(self):
        return self._Jst
    
    @property
    def state(self):
        return self._state

    @state.setter
    def state(self, state):
        if isinstance(state, list):
            assert (len(state) == self._dim)
            assert (len(state[0]) == self._dim)
        elif isinstance(state, np.ndarray):
            assert (state.shape == (self._dim, self._dim))
        else:
            raise TypeError("only support list and np.ndarray")
            
        for i in range(self._dim):
            for j in range(self._dim):
                assert (state[i][j] == 1 or state[i][j] == -1)
        self._state = np.array(state)
    
    @Js.setter
    def Js(self, Js):
        self._Js = Js
    
    @Jst.setter
    def Jst(self, Jst):
        self._Jst = Jst
        
### helper functions ### 
def sigmoid(x):
    return 1/(1+math.exp(-x))

def in_bounds(i,j,n):
    return 0 <= i < n and 0 <= j < n

def get_random_perm(n: int):
    grid_points = [(i,j) for i in range(n) for j in range(n)]
    random.shuffle(grid_points)
    return grid_points

def sample_temp_index(idx: int, num_temps: int):
    if idx == 0: 
        return 1
    elif idx == num_temps-1: 
        return num_temps-2
    else: 
        return idx + (2*np.random.randint(2) - 1)

### helper functions ### 

def gibbs_sampler_tempering(model: Ising, temps: np.ndarray, betas: np.ndarray, num_iters: int):
    n = model.dim
    num_temps = len(temps)
    Js, Jst = model.Js, model.Jst
    # compute partition function for each temp
    logZs = [estimate_logZ(n, Js, Jst, temp, betas, num_iters) for temp in temps]
    
    x = model.state
    T_idx = 0
    T = temps[T_idx]
    for iter in range(num_iters):
        if random.random() < 0.5: 
            # run the chain with current temp (x,T) -> (x',T)
            gibbs_sampler_sweep(x, Js, Jst, T)
        else:
            # propose new temp 
            T_idx_proposal = sample_temp_index(T_idx, num_temps)
            T_proposal = temps[T_idx_proposal]
            
            # compute acceptance probability in log space and then compute exp at end for stability
            log_num = log_unnormalized_p(x, Js, Jst, T_proposal) - logZs[T_idx_proposal]
            log_denom = log_unnormalized_p(x, Js, Jst, T) - logZs[T_idx]
            alpha = min(1, math.exp(log_num - log_denom))
            
            # (x,T) -> (x,T') if we accept
            if random.random() < alpha: 
                T_idx, T = T_idx_proposal, T_proposal
                
    
    
def estimate_logZ(n: int, Js: float, Jst: float, temp: float, betas: np.ndarray, num_iters: int):
    # leverage annealed importance sampling to estimate Z_temp
    ests = []
    for _ in range(num_iters):
        # log(z0)
        running_sum = n*n*math.log(2)
        x = 2*np.random.randint(0, 2, (n, n)) - 1
        for j in range(1, 1001): # TODO can implement very efficient code to do this
            # log phat1(x1)
            num = log_unnormalized_p(x, Js, Jst, temp/betas[j])     
            # log phat0(x1)
            denom = log_unnormalized_p(x, Js, Jst, temp/betas[j-1]) if j != 1 else 0 # log1=0
            # update
            running_sum += (num - denom)            
            # sample x2
            gibbs_sampler_sweep(x, Js, Jst, temp/betas[j])
        ests.append(running_sum)
    return sum(ests) / num_iters


def gibbs_sampler(model: Ising, iters: int):
    samples = []
    for i in range(iters):
        gibbs_sampler_sweep(model.state, model.Js, model.Jst)
        if i % 100 == 0:
            samples.append(np.copy(model.state))
    return samples

def gibbs_sampler_sweep(x: np.ndarray, Js: float, Jst: float, temp: float = 1.0):
    # this function mutates the state of the input config returns an updated state
    n = x.shape[0]
    random_perm = get_random_perm(n)
    for (i,j) in random_perm:
        p = total_conditional(x, Js, Jst, temp, i, j)
        rn = random.random()
        x[i,j] = 1 if rn < p else -1

def log_unnormalized_p(x: np.ndarray, Js: float, Jst: float, temp: float):
    # compute -E(x) of model
    n = x.shape[0]
    log_phat = 0
    for i in range(n):
        for j in range(n):
            log_phat += Js*x[i,j]
            # only go down / right if in bounds to count each edge exactly once
            if i < n-1:
                log_phat += Jst*x[i,j]*x[i+1,j]
            if j < n-1:
                log_phat += Jst*x[i,j]*x[i,j+1]
    return log_phat/temp

def total_conditional(x: np.ndarray, Js: float, Jst: float, temp: float, i:int, j: int):
    # compute P(xij = 1 | x_all)
    n = x.shape[0]
    val = Js
    if i < n-1:
        val += x[i+1, j]*Jst
    if 0 < i: 
        val += x[i-1, j]*Jst
    if j < n-1: 
        val += x[i, j+1]*Jst
    if 0 < j:
        val += x[i, j-1]*Jst
    return sigmoid(2*val / temp)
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
        
def sigmoid(x):
    return 1/(1+math.exp(-x))

def in_bounds(i,j,n):
    return 0 <= i < n and 0 <= j < n

DIRECTIONS = [(0,1),(1,0),(0,-1),(-1,0)]


### Q2: AIS ###
def log_unnormalized_p(state, Js, Jst):
    """
    Calculate the un-normalized probalitity of Ising models with parameters Js and Jst, i.e. log(\hat{p}) in Eqn B.1.
    Input:
    (1) state:a numpy array representing the states of the Ising model 
    (2) Js: a float number denoting weights of Ising models
    (3) Jst: a float number denoting weights of Ising models
    Output: a float number representing the un-normalized log potential of the state 
    """
    n = state.shape[0]
    total = 0
    for i in range(n):
        for j in range(n):
            # compute mono term
            total += Js * state[i][j]
            # compute neighborhood terms
            for di, dj in [(1,0), (0,1)]: # down and right only
                new_i, new_j = i + di, j + dj
                if not in_bounds(new_i, new_j, n):
                    continue
                total += Jst * state[i][j] * state[new_i][new_j]
    return total 

def log_unnormalized_p_fast(state, Js, Jst):
    unary = Js * np.sum(state)
    # pairwise: right neighbors + down neighbors
    pairwise = Jst * (np.sum(state[:, :-1] * state[:, 1:]) + 
                      np.sum(state[:-1, :] * state[1:, :]))
    return unary + pairwise

# black box
def pairwise_sum(state):
    return (np.sum(state[:, :-1] * state[:, 1:]) + 
            np.sum(state[:-1, :] * state[1:, :]))

def annealed_importance_sampler(p0: Ising, pG: Ising, temps, iters: int):
    grid_size = p0._dim
    pBeta = Ising(grid_size, 0, 0)
    cords = [(i,j) for i in range(grid_size) for j in range(grid_size)]
    log_ZG_estimates = np.zeros(shape=(iters,))
    log_Z0 = math.log(2)*grid_size*grid_size
    for iter in range(iters):
        # sample x1 from p0
        zhat = 0
        x = sample_ising(p0, cords)
        # set annealed distribution for next sample
        for temp in temps: 
            ps = pairwise_sum(x)
            zhat += (0.001*ps)
            # zhat += (log_unnormalized_p_fast(x, 0, temp) - log_unnormalized_p_fast(x, 0, temp-0.001))
            pBeta.state = x
            pBeta.Jst = temp
            x = sample_ising(pBeta, cords)
        log_ZG_estimates[iter] = zhat + log_Z0
    mean = np.mean(log_ZG_estimates)
    std = np.std(log_ZG_estimates)
    return mean, std
            

def importance_sampler(target:Ising, 
                       proposal:Ising, 
                       grid_size:int = 10,
                       rounds:int = 5,
                       num_samples:int = 500_000):
    """
    Estimate the partition function for target using samples from proposal distribution 
    p(x) = p_hat(x) / Z
    NOTE: log(sum phat/q) neq sum log phat / q
    Importance sampler passes the sanity check
    """
    log_z_estimates = np.zeros(shape=(rounds,))
    for round in range(rounds):
        # keep list of estimates
        phat_over_q = np.zeros(shape=(num_samples,))
        # proposal unif distribution (Jt = Jst = 0)
        q_const = 1 / 2 ** (grid_size * grid_size)
        cords = [(i,j) for i in range(grid_size) for j in range(grid_size)]
        # loop number of samples
        for iter in range(num_samples):
            # sample from proposal
            sample = sample_ising(proposal, cords)
            # compute unnormalized density p_hat(x)
            log_p_hat = log_unnormalized_p_fast(sample, target.Js, target.Jst)
            p_hat = math.exp(log_p_hat)
            # update estimate list
            phat_over_q[iter] = p_hat / q_const
        # compute mean and std of estimate 
        log_z = np.log(np.mean(phat_over_q))
        log_z_estimates[round] = log_z
    mean = np.mean(log_z_estimates)
    std = np.std(log_z_estimates)
    return mean, std

### Q1: gibbs ###
def conditional(state, i, j, Js, Jst, n):
    '''
    Calculate the conditional probability in part (a). 
    Inputs: 
    (1) state:a numpy array representing the states of the Ising model 
    (2) i, j: the indices of the target state
    (3) Js: a float number denoting weights of Ising models
    (4) Jst: a float number denoting weights of Ising models
    Outputs: a float number between 0 and 1 representing the conditional probability in part (a)
    '''
    # loop over neighboring variables
    neighborhood = 0
    for di, dj in DIRECTIONS:
        new_i, new_j = i + di, j + dj
        if in_bounds(new_i, new_j, n):
            neighborhood += Jst*state[new_i][new_j]
    # compute pr(xij=1 | x_{-1})
    p = sigmoid(2*(Js+neighborhood))
    return p

def conditional_fast(state, i, j, Js, Jst, n):
    neighborhood = 0
    if i > 0:     neighborhood += state[i-1, j]
    if i < n-1:   neighborhood += state[i+1, j]
    if j > 0:     neighborhood += state[i, j-1]
    if j < n-1:   neighborhood += state[i, j+1]
    return sigmoid(2 * (Js + Jst * neighborhood))

def sample_ising(ising_model: Ising, cords) -> np.ndarray:
    n = ising_model._dim
    idxs = list(range(n*n))
    random.shuffle(idxs)
    # loop over random permutation of cordinates
    for idx in idxs:
        i,j = cords[idx]
        # compute conditional p for this variable
        p = conditional_fast(ising_model.state, i, j, ising_model.Js, ising_model.Jst, n)
        
        # sample a bernouli that is 1 with p and -1 with 1-p and update state
        rn = random.random()
        if rn < p: 
            ising_model.state[i][j] = 1
        else:
            ising_model.state[i][j] = -1
    return ising_model.state

def run_gibbs_sampler(ising_model:Ising, iters):
    """
    Gibbs sampling algorithm 
    """
    # keep track of list of all samples
    recorded_samples = []
    n = ising_model.dim
    cords = [(i,j) for i in range(n) for j in range(n)]

    # loop over iterations
    for iter in range(iters):
        _ = sample_ising(ising_model, cords)
        
        if iter % 100 == 0:
            recorded_samples.append(ising_model.state.copy())    
    recorded_samples.append(ising_model.state.copy())
    # return list of all samples
    return recorded_samples

if __name__ == "__main__":
    ### Q2: Annealed Importance Sampling ###
    # n = 3
    n = 10
    p0 = Ising(n,0,0) # proposal/base distribution 
    pG = Ising(n,0,1) # target distribution
    iters = 1_000
    temps = [i/1_000 for i in range(1,1_001)]
    
    mean, std = annealed_importance_sampler(p0, pG, temps, iters)
    print(f"estimate for log partition function using annealed importance sampling: mean={mean} | std={std}")
    # IS
    mean, std = importance_sampler(pG,p0, n)
    print(f"estimate for log partition function using importance sampling: mean={mean} | std={std}")
    
    ### Q1: run gibbs sampler ###
    # T = 400 # iters
    # n = 100 # grid dims
    # Js_list = [0]
    # Jst_list = [0.25, 0.50, 1, 10]
    # all_samples = []
    # titles = []
    # for Js in Js_list: 
    #     for Jst in Jst_list:
    #         ising_model = Ising(n, Js, Jst)
    #         samples = run_gibbs_sampler(ising_model, T)
    #         all_samples.append(samples)
    #         iter = 0
    #         for sample in samples: 
    #             print(f"visualizing states for js={Js} and Jst={Jst}")
    #             title = f"js={Js}_Jst={Jst}_iter={iter}.png"
    #             visualize_state(sample, title=title, file_path=title)
    #             titles.append(title)
    #             iter += 100 
    # merge_images(titles, 4, 5, "gibbs_submission.png")
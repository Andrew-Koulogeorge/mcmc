"""
@author Andrew Koulogeorge
MCMC methods for Ising Models
"""
import numpy as np
import math
from plot_utils import visualize_state, merge_images
import random
import matplotlib.pyplot as plt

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

def gibbs_sampler_tempering(model: Ising, temps: np.ndarray, num_iters: int, betas_ais: np.ndarray, num_iters_ais: int):
    n = model.dim
    num_temps = len(temps)
    Js, Jst = model.Js, model.Jst
    # 1) estimate log partition function for each temp using annealed importance sampling
    logZs = [estimate_logZ_ais(n, Js, Jst, temp, betas_ais, num_iters_ais)[0] for temp in temps]
    # init model
    x = model.state
    # T_idx = 0
    T_idx = 10
    T = temps[T_idx]
    
    # book keeping #
    temp_tracker = [T]       # record the temp at each iteration
    sum_config = [x.sum()]   # record sum of configuration values
    sum_config_T1 = []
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
        xsum = x.sum()
        temp_tracker.append(T)
        sum_config.append(xsum)
        if abs(T-1.0) < 1e-5:
            sum_config_T1.append(xsum)
    return (temp_tracker, sum_config, sum_config_T1)
    
    
def estimate_logZ_ais(n: int, Js: float, Jst: float, temp: float, betas: np.ndarray, num_iters: int):
    # leverage annealed importance sampling to estimate Z_temp
    ests = []
    for _ in range(num_iters):
        # log(z0)
        running_sum = n*n*math.log(2)
        x = 2*np.random.randint(0, 2, (n, n)) - 1
        for j in range(1, len(betas)): # TODO can implement very efficient code to do this
            # log phat1(x1)
            num = log_unnormalized_p(x, Js, Jst, temp/betas[j])     
            # log phat0(x1)
            denom = log_unnormalized_p(x, Js, Jst, temp/betas[j-1]) if j != 1 else 0 # log1=0
            # update
            running_sum += (num - denom)            
            # sample x2
            gibbs_sampler_sweep(x, Js, Jst, temp/betas[j])
        ests.append(running_sum)
    ests = np.array(ests)
    return ests.mean(), ests.std()

def importance_sampler(n: int, Js: float, Jst: float, n_samples: int):
    # proposal is unif over n^2 states
    q_x = 1 / (2 ** (n*n))
    estimates = np.zeros(n_samples)
    for idx in range(n_samples):
        x = 2*np.random.randint(0, 2, (n,n))-1
        estimates[idx] = math.exp(log_unnormalized_p(x, Js, Jst, 1))/q_x # doing log (average), but var hard to compute
        # estimates[idx] = log_unnormalized_p(x, Js, Jst, 1) - math.log(q_x) # doing log (average), but var hard to compute
    return math.log(estimates.mean()), 0
    # return estimates.mean(), estimates.std()
    
def gibbs_sampler(model: Ising, iters: int):
    samples = []
    sum_config = [model.state.sum()]
    for i in range(iters):
        gibbs_sampler_sweep(model.state, model.Js, model.Jst)
        if i % 100 == 0:
            samples.append(np.copy(model.state))
        sum_config.append(model.state.sum())
    samples.append(np.copy(model.state))
    return samples, sum_config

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


def question_a():
    ### Gibbs Sampling ###
    T = 400 # iters
    n = 100 # grid dims
    Js_list = [0]
    Jst_list = [0.25, 0.50, 1, 10]
    all_samples = []
    titles = []
    for Js in Js_list: 
        for Jst in Jst_list:
            ising_model = Ising(n, Js, Jst)
            samples, _ = gibbs_sampler(ising_model, T)
            all_samples.append(samples)
            iter = 0
            for sample in samples: 
                print(f"visualizing states for js={Js} and Jst={Jst}")
                title = f"js={Js}_Jst={Jst}_iter={iter}.png"
                visualize_state(sample, title=title, file_path=title)
                titles.append(title)
                iter += 100 
    merge_images(titles, 4, 5, "gibbs_submission.png")    

def question_b():
    ### importance sampling w/ annealing ###
    # n = 3 
    n = 10
    K = 1000
    M = 1000
    Js, Jst = 0, 1
    betas = [i/K for i in range(K+1)] 
    mu_est_ais, sigma_est_ais = estimate_logZ_ais(n, Js, Jst, temp=1.0, betas=betas, num_iters=1000)
    print(f"mu, sigma est ais {mu_est_ais} | {sigma_est_ais}")
    A = []
    for _ in range(5):
        mu_est_is, _ = importance_sampler(n, Js, Jst, 500_000)
        A.append(mu_est_is)
    print(f"mu est is {np.array(A).mean()} | {np.array(A).std()}")

def question_c():
    ### tempered gibbs sampling ###
    n = 5
    Js_list = [0]
    Jst_list = [1.0, 1.2, 1.5, 2.0]
    temps = np.linspace(0.5, 2.0, 31).tolist()
    iters = 100_000
    # params for ais estimation of partition function
    K_ais = iters_ais = 50
    betas_ais = [0.02*i for i in range(K_ais+1)] 
    filenames = []  # collect in row-major order: 4 rows x 5 cols
    for Js in Js_list: 
        for Jst in Jst_list: 
            model = Ising(n, Js, Jst)
            # run standard gibbs sampler 
            _, sum_config_vanilla = gibbs_sampler(model, iters)
            model.init_state()
            # run tempered gibbs sampler
            gibbs_temp_t, sum_config_t, sum_config_t1 = gibbs_sampler_tempering(model, temps, iters,
                                                                               betas_ais, iters_ais)
            iters_v = range(len(sum_config_vanilla))
            iters_t = range(len(sum_config_t))
            # NOTE: Plotting code was generated by Claude
            # Plot 1: Vanilla temperature
            fname = f'vanilla_temp_Jst{Jst}.png'
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.axhline(y=1.0, color='blue')
            ax.set_xlabel('Iteration')
            ax.set_ylabel('Temperature')
            ax.set_title(f'Vanilla Temp (Jst={Jst})')
            plt.tight_layout()
            plt.savefig(fname, dpi=150)
            plt.close()
            filenames.append(fname)

            # Plot 2: Tempered temperature
            fname = f'tempered_temp_Jst{Jst}.png'
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.plot(iters_t, gibbs_temp_t, linewidth=0.2)
            ax.set_xlabel('Iteration')
            ax.set_ylabel('Temperature')
            ax.set_title(f'Tempered Temp (Jst={Jst})')
            plt.tight_layout()
            plt.savefig(fname, dpi=150)
            plt.close()
            filenames.append(fname)

            # Plot 3: Vanilla magnetization
            fname = f'vanilla_mag_Jst{Jst}.png'
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.plot(iters_v, sum_config_vanilla, linewidth=0.2)
            ax.set_ylim(-n * n, n * n)
            ax.set_xlabel('Iteration')
            ax.set_ylabel('Sum of Assignments')
            ax.set_title(f'Vanilla Mag (Jst={Jst})')
            plt.tight_layout()
            plt.savefig(fname, dpi=150)
            plt.close()
            filenames.append(fname)

            # Plot 4: Tempered magnetization
            fname = f'tempered_mag_Jst{Jst}.png'
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.plot(iters_t, sum_config_t, linewidth=0.2)
            ax.set_ylim(-n * n, n * n)
            ax.set_xlabel('Iteration')
            ax.set_ylabel('Sum of Assignments')
            ax.set_title(f'Tempered Mag (Jst={Jst})')
            plt.tight_layout()
            plt.savefig(fname, dpi=150)
            plt.close()
            filenames.append(fname)

            # Plot 5: Histogram at T=1
            fname = f'tempered_T1_hist_Jst{Jst}.png'
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.hist(sum_config_t1, bins=range(-n * n, n * n + 2), edgecolor='black')
            ax.set_xlabel('Sum of Assignments')
            ax.set_ylabel('Count')
            ax.set_title(f'T=1 Samples (Jst={Jst})')
            plt.tight_layout()
            plt.savefig(fname, dpi=150)
            plt.close()
            filenames.append(fname)

            print(f'Jst={Jst} done. T=1 samples: {len(sum_config_t1)}')

        # 4 rows (Jst values) x 5 cols (plot types)
        merge_images(filenames, n_rows=4, n_cols=5, output_path='question_c.png')
        print('Merged image saved to all_plots.png')
                

if __name__ == "__main__":
    # question_a()
    # question_b()
    # question_c()
    pass
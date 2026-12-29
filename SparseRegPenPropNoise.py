"""
using linear regression and L1 reg to rediscover pendulum dynamics from noisy data

true physics: second derivative of theta with respect to time = -g/L * sin(theta)

We'll give multiple possible terms (theta, sin(theta), etc) and see if it can
find the appropriate terms needed

we pretend that we do not know the equation and see if the computer can work it out

Here we are trying to see at what noise level and what angles size does sparse rregression break
and cause it to favor other terms that ust sin(theta) (most notably theta)

The actual formula is -(g/L) * sin(theta) = d^2theta/dt^2

At small angles, the taylor series approimation of sin(theta) ~ theta becomes useful
and we are going to see if the model favors theta for smaller angles

The model can be concidered succesful if it isolates only the sin(theta) term and 
the weight assigned is within 5% of -9.8 (concidering length of pendulum to be one)

We use linear regression using gradient descent along with L1 regularization + soft thresholding
to isolate which weights matter adn whihc don't (drop any terms that don't). Then use 
debiasing to calculate the final value fro the weigths the model kept

Finally, results are plotted in heat maps (if it isolates only sin(theta), if it 
isolates only theta, and the difference between an only sin(theta) model 
and an only theta model))

Only numpy is used (no black box libraries)
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Part 1: simulating real world data
G_true = 9.81 #gravity
L_true = 1.0 #length of pendulum in meters

AMPLITUDES = [0.05, 0.1, 0.2, 0.35, 0.6, 1.0, 1.7, 2.8]   # largest release angle (rad)
NOISES     = [0.001, 0.01, 0.03, 0.1, 0.3]  # noise as fraction of each signal's std
LAMBDAS    = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
TRIALS     = 10

SIN, THETA = 2, 0 #what clumns they are gonna be

rng = np.random.default_rng(seed=0) # create random num generator

def true_accel(theta):
    """compute true acceleration of true pendulum given angle theta"""
    return -(G_true/L_true) * np.sin(theta) #derived equation, see pictures of hand written derivation

def simulate_pendulum(theta0, dt = 0.01, num_steps = 500):
    """
    500 simulations of pendulum with noise added to be used as training data
    state is [theta, omega] where omega is angular velocity and that is d(theta)/dt

    returns array of theta and omega for every time step
    """

    th, w = theta0.copy(), np.zeros_like(theta0) #angular velcotiy zero --> released from rest
    all_th, all_w = [], []
    

    #Runge-Kutta (RK4)
    # the slope changes during each step (dt = 0.01 which is not infinitely small)
    # So we take the weighted average of the slope through out the step and it's sort of like a Eurler Approximation
    
    for i in range(num_steps):
        #get current angle and angular velocity from list and give them easy names
        all_th.append(th)
        all_w.append(w)

        #get the slope 4 times and blend them (start. 2xmiddle, end)

        # at start theta changes at rate of angular velocity and omega changes at rate of true acceel

        k1t, k1w = w, true_accel(th)

        # guess 2 slopes are halfway through the step (dt/2) 
        # use guess one t predict guess 2
        k2t, k2w = w+0.5*dt*k1w, true_accel(th+0.5*dt*k1t)

        #guess 3 still half way but now we use guess two to predict 
        k3t, k3w = w+0.5*dt*k2w, true_accel(th+0.5*dt*k2t)

        # guess 4 at the end of the step
        k4t, k4w = w + k3w*dt, true_accel(th + k3t*dt)

        # blend the wighted average (weight: 1/6, 1/3, 1/3, 1/6)
        th = th + dt/6*(k1t + 2*k2t + 2*k3t + k4t) # the next theta angle will be this
        w = w + dt/6*(k1w + 2*k2w + 2*k3w + k4w) # the next angular velocity will be this

    return np.ravel(all_th), np.ravel(all_w) # flatten matrices (timse steps x pendulums) into 1D arrays



def make_data(amplitude, noise, rng):
    # 20 pendulums released from rest with half to full chosen aplitude
    theta0 = amplitude * rng.uniform(0.5, 1.0, 20) * rng.choice([-1, 1], 20) # random factors between half and full and which side does it start on
    theta, omega = simulate_pendulum(theta0) # this return two seperate vectors of 10000 values
    alpha = true_accel(theta) # also 10000 values
    th = theta + rng.normal(0, noise*theta.std(), theta.shape) #angle #bigger starting theta leads to a bigger swing --> the noise is proportional to the size of theta baiscally
    om = omega + rng.normal(0, noise*omega.std(), omega.shape) # anglular vel
    al = alpha + rng.normal(0, noise*alpha.std(), alpha.shape) # angular accel
    s = np.sin(th)
    X = np.column_stack([th, om, s, np.cos(th), th**2, th**3, om**2, th*om, s*om])
    return X, al



def soft_threshold(z, t):
    # shrink towards zero, and if it comes really near, set it to zero
    return np.sign(z)*np.maximum(np.abs(z) - t, 0.0) # if the abselute value os t away from 0, set to 0

def train(X, y, lam, num_iters=400000, tol=1e-15):
    """
    train a linear regression model with L1 regularization (Lasso)
    X is the input data, y is the target, lam is the regularization strength
    """

    n, d = X.shape
    XtX = X.T @ X/n # measures how the columns relate to eachother
    Xty = X.T @ y/n # measures how the columns relate to the target

    # how much to step down by for soft thresholding and learning rate
    step = 1.0 / np.linalg.eigvalsh(XtX).max() # step size for gradient descent, based on the largest eigenvalue of XtX (how sharply the landscape cuves at it steepest)

    w, v, t = np.zeros(d), np.zeros(d), 1.0

    for _ in range(num_iters):
        w_new = soft_threshold(v - step*(XtX @ v - Xty), lam*step)
        if (v - w_new) @ (w_new - w) > 0:      # momentum overshot: reset it --> pointing wrong way
            t = 1.0
        t_new = (1 + np.sqrt(1 + 4*t*t)) / 2 # grow momentum as you continue learning
        v = w_new + (t - 1)/t_new * (w_new - w) # look ahead of current weight in direeccion we are moving
        done = np.max(np.abs(w_new - w)) < tol # if weight barely moved this iteratin, end
        w, t = w_new, t_new
        if done:
            break
    return w

def to_og_units(w_std, x_mean, x_std, y_mean): # this isn't used anywhere; I upgraded to debiasing
    w = w_std / x_std
    b = y_mean - x_mean @ w
    return w, b

def debias(X, y, keep):
    # take the wieghts the initial gradient decent found as important and recalculate the actual value
    # that way removes the chnages made by L1 regularization and lstsq calculates the value for whihc the cost func has slop of zero (converges)
    w = np.zeros(X.shape[1]) # columns
    b = y.mean() 
    if keep.any():
        A = np.column_stack([X[:, keep], np.ones(len(y))]) # all rows but only the columns that have values marked true, lasst column for bias
        sol, *_ = np.linalg.lstsq(A, y, rcond=None) #least squares no penalty this time thoug, unused terms already gone
        w[keep] = sol[:-1] # all numbers but the last one whihc is the bias
        b = sol[-1]
    return w, b


def discover(X, y, X_val, y_val): # X_val and y_val are validation data to make sure mdoel isn't overfitting to noise
    Xs = (X - X.mean(0)) / X.std(0)
    ys = (y - y.mean()) / y.std()

    models = []
    for lam in LAMBDAS:
        keep = np.abs(train(Xs, ys, lam)) > 1e-8 # trained weigths using Lasso are stored as true or false based on wheter or not they are practically more than zero
        w, b = debias(X, y, keep) # find the real weights for terms that are kept
        error = np.sqrt(np.mean((X_val @ w + b - y_val) ** 2))
        models.append((keep.sum(), error, w))
    best = min(m[1] for m in models) # find the model with the lowest error (column 1)
    good = [m for m in models if m[1] <= 1.02*best] #any models with 2 percent error or less from the best model are concidered good
    return min(good, key=lambda m: (m[0], m[1]))[2] # find the one with the least terms (and least error as tie breaker) and reurn its weights

def theta_penalty(X, y, X_val, y_val):
    """How much worse (in %) is theta alone than sin(theta) alone on new data?
    Near 0% means the data can barely tell the two laws apart --> taylor series approx works."""
    errors = []
    for column in (SIN, THETA):
        keep = np.arange(X.shape[1]) == column
        w, b = debias(X, y, keep) # caluclate wieght for only that column using simulated data
        errors.append(np.sqrt(np.mean((X_val @ w + b - y_val) ** 2))) #MSE cost
    return 100 * (errors[1] / errors[0] - 1) #sin model dived by theta model

def found(w, column):
    """Is this the ONLY term, with a coefficient within 5% of -g/L?"""
    only = list(np.flatnonzero(w)) == [column] #boolean
    return only and abs(w[column] + G_true/L_true) < 0.05*G_true/L_true #boolean


#7x8 tables for comparison of mdoels across noise and aplitude
exact = np.zeros((len(NOISES), len(AMPLITUDES)))   # found sin(theta)
taylor = np.zeros_like(exact)                      # found theta instead
penalty = np.zeros_like(exact)                     # cost of using theta

for i, noise in enumerate(NOISES):
    for j, amp in enumerate(AMPLITUDES):
        for trial in range(TRIALS):
            rng = np.random.default_rng(trial) #different randomaness per trail
            X, y = make_data(amp, noise, rng) #trainging data
            X_val, y_val = make_data(amp, noise, rng) # validation data
            w = discover(X, y, X_val, y_val) #pick best model
            exact[i, j] += found(w, SIN) / TRIALS #adds 1/10 for each success
            taylor[i, j] += found(w, THETA) / TRIALS
            penalty[i, j] += theta_penalty(X, y, X_val, y_val) / TRIALS
    print(f"finished noise = {noise}")


# All matplot lib plotting of the heat map --> I asked Claude to do this for me
fig, axes = plt.subplots(1, 3, figsize=(21, 5.5), constrained_layout=True)
panels = [
    (exact, "Found sin(theta): the true law", 1, "{:.0%}"),
    (taylor, "Found theta: small-angle law", 1, "{:.0%}"),
    (penalty, "Extra error if theta replaces sin(theta), in %", 5, "{:.2f}"),
]
for ax, (grid, title, top, fmt) in zip(axes, panels):
    im = ax.imshow(grid, origin="lower", vmin=0, vmax=top, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(AMPLITUDES)), AMPLITUDES)
    ax.set_yticks(range(len(NOISES)), NOISES)
    ax.set_xlabel("largest release angle (rad)")
    ax.set_ylabel("noise std / signal std")
    ax.set_title(title)
    for i in range(len(NOISES)):
        for j in range(len(AMPLITUDES)):
            ax.text(j, i, fmt.format(grid[i, j]), ha="center", va="center",
                    color="black" if grid[i, j] > 0.6*top else "white")
    fig.colorbar(im, ax=ax)
out_path = Path(__file__).with_name("pendulum_heatmap_proportional_noise.png")
plt.savefig(out_path, dpi=150)
print(f"saved to {out_path}")
plt.show()

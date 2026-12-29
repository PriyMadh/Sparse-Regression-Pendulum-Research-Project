"""
using linear regression and L1 reg to rediscover pendulum dynamics from noisy data

true physics: second derivative of theta with respect to time = -g/L * sin(theta)

We'll give multiple possible terms (theta, sin(theta), etc) and see if it can
find the appropriate terms needed

Only numpy is used (no black box libraries)
"""

import numpy as np

# Part 1: simulating real world data
G_true = 9.81 #gravity
L_true = 1.0 #length of pendulum in meters

rng = np.random.default_rng(seed=0) # create random num generator

def true_accel(theta):
    """compute true acceleration of true pendulum given angle theta"""
    return -(G_true/L_true) * np.sin(theta) #derived equation, see pictures of hand written derivation

def simulate_pendulum(theta0, omega0, dt = 0.01, num_steps = 500):
    """
    500 simulations of pendulum with noise added to be used as training data
    state is [theta, omega] where omega is angular velocity and that is d(theta)/dt

    returns array of theta and omega for every time step
    """

    theta = np.zeros(num_steps)
    omega = np.zeros(num_steps)
    theta[0], omega[0] = theta0, omega0 #setting theta and omega's initial vals

    for i in range(num_steps-1):
        #get current angle and angular velocity from list and give them easy names
        th, w = theta[i], omega[i]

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
        theta[i+1] = th + dt/6*(k1t + 2*k2t + 2*k3t + k4t) # the next theta angle will be this
        omega[i+1] = w + dt/6*(k1w + 2*k2w + 2*k3w + k4w) # the next angular velocity will be this

    return theta, omega

all_theta, all_omega, all_theta_small, all_omega_small = [],[], [], []

for i in range(20): #simulate 20 pendulums with different initial conditions
    th0, om0 = rng.uniform(-2.5, 2.5), rng.uniform(-3.0, 3.0)
    # theta shows big swing about plus/minus 143  deg
    th0_small, om0_small = rng.uniform(-0.15, 0.15), rng.uniform(-1.0, 1.0) #smaller angles and angular velocity to see if model will use Taylor series approximation
    th, om = simulate_pendulum(th0, om0)    
    th_small, om_small = simulate_pendulum(th0_small, om0_small)
    all_theta.append(th) # 20 lists of 500 angles each
    all_omega.append(om)
    all_theta_small.append(th_small)
    all_omega_small.append(om_small)

theta = np.concatenate(all_theta) # 10000 angles
omega = np.concatenate(all_omega) # 10000 angular velocities
theta_small = np.concatenate(all_theta_small)
omega_small = np.concatenate(all_omega_small)

alpha = true_accel(theta) # 10000 true accelerations
alpha_small = true_accel(theta_small)

# make data rough, with noise shaped like bell cuve centers at zero
theta_noisy = theta + rng.normal(0, 0.01, size=theta.shape)# add noise to theta
omega_noisy = omega + rng.normal(0, 0.01, size=omega.shape)# add noise to omega
alpha_noisy = alpha + rng.normal(0, 0.01, size=alpha.shape)# add noise to true accelerations
theta_noisy_small = theta_small + rng.normal(0, 0.01, size=theta.shape)
omega_noisy_small = omega_small + rng.normal(0, 0.01, size=omega.shape)
alpha_noisy_small = alpha_small + rng.normal(0, 0.01, size=alpha.shape)

# Part 2: create columns of possible candiate terms

names = ["theta","omega", "sin(theta)", "cos(theta)", "theta^2", 
         "theta^3", "omega^2", "theta*omega", "sin(theta)*omega"]

# make array (10000 rows of time stamps, 9 columns of possible terms computed from simulated data)
X = np.column_stack([theta_noisy, omega_noisy, np.sin(theta_noisy), np.cos(theta_noisy),
                     theta_noisy**2, theta_noisy**3, omega_noisy**2, theta_noisy*omega_noisy, np.sin(theta_noisy)*omega_noisy])

X_small = np.column_stack([theta_noisy_small, omega_noisy_small, np.sin(theta_noisy_small), np.cos(theta_noisy_small),
                     theta_noisy_small**2, theta_noisy_small**3, omega_noisy_small**2, theta_noisy_small*omega_noisy_small, np.sin(theta_noisy_small)*omega_noisy_small])

y = alpha_noisy # this will be the target for the model
y_small = alpha_noisy_small


# Part 3, we gotta make sure to standardize because L1 will work disspropotaionately otherwise

x_mean = np.mean(X, axis=0)
x_std = np.std(X, axis=0)
Xs = (X - x_mean)/x_std #standardize X

x_small_mean = np.mean(X_small, axis =0)
x_small_std = np.std(X_small, axis = 0)
Xs_small = (X_small - x_small_mean)/x_small_std

y_mean = np.mean(y)
y_centered = y - y_mean #center y

y_small_mean = np.mean(y_small)
y_small_centered = y_small - y_small_mean


# Part 4, the L1 regularized regression (Lasso)

def soft_threshold(z, t):
    # shrink towards zero, and if it comes really near, set it to zero
    return np.sign(z)*np.maximum(np.abs(z) - t, 0.0) # if the abselute value os t away from 0, set to 0

def train(X, y, lam, num_iters = 5000, tol = 1e-6):
    """
    train a linear regression model with L1 regularization (Lasso)
    X is the input data, y is the target, lam is the regularization strength
    """

    n, d = X.shape
    XtX = X.T @ X/n # measures how the columns relate to eachother
    Xty = X.T @ y/n # measures how the columns relate to the target

    step = 1.0 / np.linalg.eigvalsh(XtX).max() # step size for gradient descent, based on the largest eigenvalue of XtX
    w = np.zeros(d)

    for i in range(num_iters):
        gradient = XtX @ w - Xty # gradient of the loss function
        w_new = soft_threshold(w - step * gradient, lam * step) # update weights with soft thresholding

        #check to see if we've converged
        if np.max(np.abs(w_new - w))<tol:
            w = w_new
            break
        w = w_new
    return w

def to_og_units(w_std, x_mean, x_std, y_mean):
    w = w_std / x_std
    b = y_mean - x_mean @ w
    return w, b

def debias(X, y, keep):
    # take the wieghts the initial gradient decent found as important and recalculate the actual value
    # that way removes the chnages made by L1 regularization and lstsq calculates the value for whihc the cost func has slop of zero (converges)
    w = np.zeros(X.shape[1])
    b = y.mean() 
    if keep.any():
        A = np.column_stack([X[:, keep], np.ones(len(y))]) # all rows but only the columns that have values marked true
        sol, *_ = np.linalg.lstsq(A, y, rcond=None) #least squares no penalty this time thoug, unused terms already gone
        w[keep] = sol[:-1] # all numbers but the last one whihc is the bias
        b = sol[-1]
    return w, b


# Part 5, train the model with different regularization strengths

print(f"True law:  theta'' = -{G_true/L_true} * sin(theta)")

for lam in [0.0, 0.01, 0.1, 1.0, 2.0]:
    w_std = train(Xs, y_centered, lam)
   # get 9 true/fale values if the term survived or not
    keep = np.abs(w_std)>1e-8
    w_final, b = debias(X, y, keep) # final calculated value for weights that matter
    pred = X@w_final +b
    print(f"lambda={lam:.3f}, weights={w_final}, bias={b:.3f}")
    error = np.sqrt(np.mean((pred - y) ** 2))
    print(f"lam = {lam}   (ERROR {error:.3f})")
    terms = [f"{w_final[i]:+.3f}*{names[i]}" for i in range(len(names)) if keep[i]]

    print(f"Surviving terms: {', '.join(terms)}   bias={b:+.3f}")

    print() #seperate reults for each lambda with a blank line

for i in range(5):
    print()

for lam in [0.0, 0.01, 0.1, 1.0, 2.0]:
    w_std = train(Xs_small, y_small_centered, lam)
   # get 9 true/fale values if the term survived or not
    keep = np.abs(w_std)>1e-8
    w_final, b = debias (X_small, y_small, keep) # final calculated value for wieghts that matter
    pred = X_small@w_final +b
    print(f"lambda={lam:.3f}, weights={w_final}, bias={b:.3f}")
    error = np.sqrt(np.mean((pred - y_small) ** 2))
    print(f"lam = {lam}   (ERROR {error:.3f})")
    terms = [f"{w_final[i]:+.3f}*{names[i]}" for i in range(len(names)) if keep[i]]

    print(f"Surviving terms: {', '.join(terms)}   bias={b:+.3f}")

    print() #seperate reults for each lambda with a blank line
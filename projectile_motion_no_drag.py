# =========================================================================
# GOAL OF THIS PROGRAM
# We make fake "measurements" of a ball thrown in the air, then ask a
# simple machine learning model to figure out the physics from them.
# The true physics says height depends on time like this:
#       height = start_height + start_speed*time - 0.5*g*time^2
# We give the model extra "junk" options (time^3 and time^4) and use
# L1 regularization to see if it learns to ignore them.
#We are essentially checking if machine learning can discover Newton's Laws
# =========================================================================

import numpy as np
np.random.seed(0) #so the random numbers are the same every time for this program
g, y0, vy0 = 9.81, 2.0, 15.0 # kinematic data (gravity acc, initial height, initial vertical speed upwards)
t = np.random.uniform(0, 3.0, 200) # 200 random number between 0 and 3 (seconds) (we'll use this for creating training data)
y = y0 + vy0*t - 0.5*g*(t**2) + np.random.normal(0, 0.15, 200) #create that 200 examples of data with some noise (0-0.15) to see if the model can adjust
m = y.shape[0]

# tc and tc^3 will decrease tg when tc is negative and t^2 and t^4 will rise tg (seperation only partial)
tc = t - t.mean() # this keep the terms uncorrelated or look differnt

#create a table of 4 columns (each a candiate term in a projectile motion kinetmatic equation)
X  = np.column_stack([tc, tc**2, tc**3, tc**4])
names  = ["tc", "tc^2", "tc^3", "tc^4"]

# scale the feautres, (t=10, t^4  = 10000) should be on same scale
mu, sigma  = X.mean(axis = 0), X.std(axis = 0) # calculate the means and standard deviation of each column
# then for every number subtract the mean and divide by the spread (centered at zero and ranges are comparable)
Xs = (X - mu) / sigma

# L1 soft thrshold funciton (so it doesn't bounce around during gradient decsent)
def soft_threshold(w, amount):
    # if shrinking it by some amount makes it negative (bounced around), make it zero instead
    return np.sign(w) * np.maximum(np.abs(w) - amount, 0)

3 # Training gradient descent
# Xs = scaled features, y = the vals, lam = L1 penalty, alpha = learning rate, iters = interations
def train(Xs, y, lam, alpha = 0.1, iters = 20000):
    w = np.zeros(Xs.shape[1]) # intitialize weights for every column of X
    b = 0.0
    for i in range (iters):
        error = Xs @ w +b - y # partial derivative of cost func
        w = w - alpha * (Xs.T @ error) / m # update w
        w = soft_threshold(w, alpha * lam) # shrink every weight to zero a little, and if they are close, we just snap them to 0
        b = b - alpha * error.mean()

    return w, b

# train the model

LAM = 0.01
w, b = train(Xs, y, LAM)
w_orig = w/sigma # the weights are scaled originally 

print(f"lambda = {LAM}")

# run through each pair of features and the weight assigned to that column
for n, wi in zip(names, w_orig):
    # if weight is zero make a note it was dropped
    note = "dropped"if wi==0 else ""
    print(f"  {n:<5} {wi:>8.3f}{note}")

print(f"estimated g = {-2 * w_orig[1]:.3f}  (true {g})")

# optimize lamba (the penalty to L1 regularization)
print("\nLambda sweep:")
for lam in [0.0, 0.001, 0.01, 0.1, 0.3]: # just a few values, nothing crazy
    w_l, _ = train(Xs, y, lam) # we dont need the bias so used an underscore
    print(f"  lam={lam:<6} weights={np.round(w_l / sigma, 3)}")


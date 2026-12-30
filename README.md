When does sparse regression fail to rediscover the Newtonian Simple Pendulum Equation?

Sparse regression can reconstruct equations from a given library of terms by using L1 regularization during training to drop terms by setting their weights to 0. I tested when it fails to rediscover the formula for an undamped simple pendulum where the second-order derivative of theta with respect to time is proportional to sin(theta)—though for small angles, theta becomes a good approximation for sin theta (Taylor Series). Using only NumPy, I applied L1-regularized linear regression to simulated data with noise to determine what weights to keep, then used an unpenalized refit to the noisy data to settle on a final value for those weights. A trial succeeded if it kept sin(theta) as the only term, and the result was within 5 percent of the true value. I ran 10 trials for each unique combination of release angle and noise, and the success rate out of the 10 trials was plotted on a heat map.

With a fixed absolute noise, failures were concentrated at small starting thetas; for an absolute noise of standard deviation 0.1 (SI units), a consistent success rate (where all ten trials succeeded) required that the release angle be at least 1.0 rad. This could be because sin(theta) ~ theta at small angles, or because the signal was getting buried in the noise. To differentiate between the factors, I scaled the noise to the standard deviation of the signal values. At noises up to 3%, every trial succeeded for maximum release angles from 0.05 to 2.8 radians. At 10%, only the largest angle had failure, and at 30%, success only occurred at 1.7 rad. The model never selected theta alone, even for small angles.

The results suggest that weak signal relative to the noise drove many of the failures rather than the small-angle approximation on its own. Noisy inputs can shrink the weights, while similar candidate terms from the library attempt to compensate for the bias. I also found that stopping optimization too early caused some apparent failures, and rerunning the program with more iterations and stricter tolerance improved results.

I then wanted to see how the model would perform with experimental data, so I made a simple pendulum using a bike axle as the pivot, a piece of dental floss, and a washer, with a length of 45 cm from the pivot to the center of the washer. I recorded 7 trials at different release angles, though I excluded the trial with the largest release angle (0.998 rad) because the washer hit the wall. From the video, I extracted the values of theta over time and estimated omega and alpha by taking the first and second derivatives of theta with respect to time. I then ran the sparse regression model separately for each of the remaining 6 trials, using all the data as training data.

Only at the smallest release angle (0.200 rad) did the model isolate sin(theta) with a weight within 5 percent of the true value (-21.8 s⁻²). However, I also compared how well a model using only theta performed against one using only sin(theta). For the 3 smallest release angles (0.200, 0.379, and 0.422 rad), replacing sin(theta) with theta changed the training root mean square error (RMSE) by +0.05%, -1.78%, and -1.05%, respectively. However, at release angles of 0.571, 0.778, and 0.856 rad, the error increased by 6.05%, 12.21%, and 48.87%, respectively. This upward trend was expected because the Taylor Series approximation of sin(theta) by theta becomes increasingly inaccurate as theta increases. The model’s inability to consistently isolate sin(theta) could be due to air resistance, camera distortion, and the amplification of noise from taking the second derivative of theta to estimate angular acceleration.

Some notes:
Noise is added independently to both theta and alpha (the target), but the noise on theta pushes the output in a constant direction and decreases the slope (the weight) to zero.
sin(theta) and theta columns are largely similar for small angles, but the noise input for both of them is the same, so the noise largely cancels when comparing the columns; that way even the small difference of theta^3 / 6 becomes apparent to the model.
Standardization makes sure that large features (theta^3) and smaller features (theta) get penalized equally by gradient descent. 
Refitting was needed because soft-thresholding nudged all the weights towards zero by a small amount (t), so I had to refit the model so the weights accurately reflected the true value the model calculated on the physics.


Please View these Images of the Heatmaps of the Results:

Constant Noise:

<img width="3150" height="825" alt="image" src="https://github.com/user-attachments/assets/dae448c2-9815-4e94-838e-de829e883c1e" />

Scaled Noise:

<img width="3150" height="825" alt="image" src="https://github.com/user-attachments/assets/0ccbb6b1-b3f7-42b4-902e-3a8d35347a4b" />

Actual Experiment (notice the increase in loss between a sine-only model and theta-only model as release angle increases):

<img width="1650" height="990" alt="image" src="https://github.com/user-attachments/assets/e35cd99f-7e42-4697-9b96-399b6d64b88c" />





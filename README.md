When does sparse regression fail to rediscover the Newtonian Simple Pendulum Equation?

Sparse regression can reconstruct equations from a given library of terms by using L1 regularization during training to drop terms by setting their weights to 0. I tested when it fails to rediscover the formula for an undamped simple pendulum where the second-order derivative of theta with respect to time is proportional to sin(theta)—though for small angles, theta becomes a good approximation for sin theta (Taylor Series). Using only NumPy, I applied L1-regularized linear regression to simulated data with noise to determine what weights to keep, then used an unpenalized refit to the noisy data to settle on a final value for those weights. A trial succeeded if it kept sin(theta) as the only term, and the result was within 5 percent of the true value. I ran 10 trials for each unique combination of release angle and noise, and the success rate out of the 10 trials was plotted on a heat map.

With a fixed absolute noise, failures were concentrated at small starting thetas; for an absolute noise of standard deviation 0.1 (SI units), a consistent success rate (where all ten trials succeeded) required that the release angle be at least 1.0 rad. This could be because sin(theta) ~ theta at small angles, or because the signal was getting buried in the noise. To differentiate between the factors, I scaled the noise to the standard deviation of the signal values. At noises up to 3%, every trial succeeded for maximum release angles from 0.05 to 2.8 radians. At 10%, only the largest angle had failure, and at 30%, success only occurred at 1.7 rad. The model never selected theta alone, even for small angles.

The results suggest that weak signal relative to the noise drove many of the failures rather than the small-angle approximation on its own. Noisy inputs can shrink the weights, while similar candidate terms from the library attempt to compensate for the bias. I also found that stopping optimization too early caused some apparent failures, and rerunning the program with more iterations and stricter tolerance improved results. Experimental data, where angular acceleration is estimated, still needs to be tested.

Some notes:
Noise is added independently to both theta and alpha (the target), but the noise on theta pushes the output in a constant direction and decreases the slope (the weight) to zero.
sin(theta) and theta columns are largely similar for small angles, but the noise input for both of them is the same, so the noise largely cancels when comparing the columns; that way even the small difference of theta^3 / 6 becomes apparent to the model.
Standardization makes sure that large features (theta^3) and smaller features (theta) get penalized equally by gradient descent. 
Refitting was needed because soft-thresholding nudged all the weights towards zero by a small amount (t), so I had to refit the model so the weights accurately reflected the true value the model calculated on the physics


Please View these Images of the Heatmaps of the Results:

<img width="3150" height="825" alt="image" src="https://github.com/user-attachments/assets/dae448c2-9815-4e94-838e-de829e883c1e" />

<img width="3150" height="825" alt="image" src="https://github.com/user-attachments/assets/0ccbb6b1-b3f7-42b4-902e-3a8d35347a4b" />




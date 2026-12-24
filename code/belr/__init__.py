"""BELR (Break-Effect Likelihood Ratio): out-of-distribution detection with a frozen generative model.

models.py    the networks, as D(y, sigma)
network.py   one pass of a network: the position v(x) of an image and its widths tau_B(x)
score.py     the distance to the training images, the score, AUROC and FPR95
data.py      configurations, image arrays, image lists
"""

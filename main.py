import torch
import torchvision
import matplotlib.pyplot as plt
import numpy as np
import ssl

ssl._create_default_https_context = ssl._create_unverified_context 
# this stops it from checking HTTPs certificate to get around certificate errors
plt.rcParams['figure.figsize'] = 14,6
# this just changes matplotlib default figure size



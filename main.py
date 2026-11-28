import torch
import torchvision
import matplotlib.pyplot as plt
import numpy as np
import ssl

ssl._create_default_https_context = ssl._create_unverified_context 
# this stops it from checking HTTPs certificate to get around certificate errors
plt.rcParams['figure.figsize'] = 14,6
# this just changes matplotlib default figure size

normalize_transform = torchvision.transforms.Compose([
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
])
# sets up for normlisation of data 

train_dataset = torchvision.datasets.CIFAR10(
    root="./CIFAR10/train", train=True, transform = normalize_transform, download=True)
# loads and downloads the training data from CIFAR10
test_dataset = torchvision.datasets.CIFAR10(
    root="./CIFAR10/test", train=False, transform = normalize_transform, download=True)
# loads and downloads the test data from CIFAR10

batch_size = 128
# sets number of images to be trained on at a time
train_loader = torch.utils.data.DataLoader(
    train_dataset, batch_size = batch_size
    )
# sets up the loader for the training data
test_loader = torch.utils.data.DataLoader(
    test_dataset, batch_size = batch_size
    )
# sets up the loader for the test data

dataiter = iter(train_loader)
# creates an iterable to fetch the batches of data
images, labels = next(dataiter)
# assigns images -> images and category number -> labels using next(...) to fetch the first batch

plt.imshow(np.transpose(torchvision.utils.make_grid(
    images[:25], normalize=True, padding=1, nrow=5).numpy(),(1,2,0)))
# arranges the first 25 images into a 5 by 5 (normalised) grid
plt.axis('off')
plt.show()
# hides the axis and shows the plot


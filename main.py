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

classes = []
# creates array (list) called classes

for batch_idx, data in enumerate(train_loader):
    x, y = data
    classes.extend(y.tolist())
# takes the batch index and the data from each batch (images and labels) 
# x takes the images, y takes the labels then they are added to the array classes

unique, counts = np.unique(classes, return_counts=True)
# this finds the number of distinct (np.unique) categories and counts
# how many times it appears
names = list(test_dataset.class_to_idx.keys())
# this extracts the category names in the same order as the label numbers
plt.bar(names, counts)
# creates a bar graph of names vs number of appearances
plt.xlabel("Target classes")
plt.ylabel("Number of training instances")
# labels the axis
plt.show()

class CNN(torch.nn.Module):
    # creates class called CNN that inherits from torch.nn.Module
    def __init__(self):
        super().__init__()
        # this sets up the models layers and the second line initialises the PyTorch base
        # class so it can manage those layers
        self.model = torch.nn.Sequential(
            # Sequential connects the layers so that one feeds into the next 
            torch.nn.Conv2d(in_channels=3,
                            out_channels=32,
                            kernel_size=3,
                            padding=1),
            # this, the first convolution, looks for patterns in images such as edges
            # or simple shapes, in_channels=3 refers to the 3 colour channels RGB and
            # out_channels=32 means it produces 32 learned feature maps, kernel_size=3
            # defines a small 3x3 window, the pixel values in this window are added up
            # these values are combined with learned values called weights, the result
            # indicates how strongly the results match a category, it will give one
            # score per category, the highest value means closest match
            # padding keeps heights and widths the same throughout the layer
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(kernel_size=2),
            torch.nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1),
            torch.nn.ReLU(),
            # ReLU adds a non linear step to the process (otherwise the different layers
            # would make no difference and essentially be one long bit of maths rendering
            # it inaccurate) it takes any negative match values and sets it to 0 and keeps
            # any positive ones this helps improve the overall accuracy
            torch.nn.MaxPool2d(kernel_size=2),
            torch.nn.Conv2d(
                in_channels=64,
                out_channels= 64,
                kernel_size=3,
                padding=1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(kernel_size=2),
            torch.nn.Flatten(),
            # flatten takes all the values produced from the feature map and turns it
            # into one long list to be processed.
            torch.nn.Linear(64 * 4 * 4, 512),
            # the first linear layer combines the image features into 512 values, the 
            # final layer produces 10 scores, one for each category (raw scoress)
            torch.nn.ReLU(),
            torch.nn.Linear(512, 10)
        )

        def forward(self, x):
            return self.model(x)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
# this checks to see if an NVIDIA graphics card is availble that is compatible with CUDA
# if not it just uses the CPU
model = CNN().to(device)
# this instantiates the model and passes it to the selected device
num_epochs= 50
# an epoch a complete pass through all the training images more=more time to learn, but 
# can lead to overfitting onto the training images
learning_rate= 0.0001
weight_decay= 0.01
# the learning rate controls how big of a change is made by the optimiser to the models
# learnable weights each time it learns from a batch, whereas weight_decay discourages
# the models learning weights from growing to large and overfitting to the training images 
criterion = torch.nn.CrossEntropyLoss()
# this is the function that compares the models 10 values to the actual category label
# and produces a number measuring how wrong the prediction was, this can be used to
# guide future training weights
optimizer= torch.optim.Adam(
    model.parameters(), lr=learning_rate, weight_decay=weight_decay)
# this creates the adam optimiser which applies the models learnable weights to reduce
# the loss. model.paramters() gives it the weights to adjust

train_loss_list = []
# creates a list called train_loss_list
for epoch in range(num_epochs): # loops for the number of epochs
    print(f"Epoch {epoch + 1} / {num_epochs}:", end=' ')
    train_loss = 0
    model.train()
    # puts the model into training mode which changes how some of the layers work
    for images, labels in train_loader: # iterates as many times as there are images/labels passed to the train_loader
        images = images.to(device)
        labels = labels.to(device)
        # sends the images and labels to the CPU/GPU to be processed by the model
        outputs = model(images)
        # runs the images through the CNN outputs, ouput will contain 10 scores one for each CIFAR10 category
        loss = criterion(outputs,labels)
        # compares the scores with the correct labels, with criterion being the cross entropy function
        optimizer.zero_grad()
        # resets the gradient (measures how changing the weights would change the score and uses this to adjust weights) so its
        # fresh for the next batch
        loss.backward()
        # this works out how learnable weight contributed to the loss & figures out which direction to adjust in
        optimizer.step()
        # tells the optimiser to adjust the weight
        train_loss += loss.item()
        # this adds the batch's loss to the current running total with .item() turning the single loss value into a regular python number
    train_loss_list.append(train_loss/len(train_loader))
    # after all training batches have processed it calculates the average batch loss and saves it to train_loss_list
    print(f"Training loss = {train_loss_list[-1]}")
    # this prints the most recently saved average loss ([-1] means the end of list)
plt.plot(range(num_epochs), train_loss_list)
# plots a graph of number of epochs vs training loss
plt.xlabel("Number of epochs")
plt.ylabel("Training Loss")
plt.show()

test_acc = 0
model.eval()
# this sets the model to evaluation mode, some of the layers will behave differently to during testing
with torch.no_grad():
    # this stops PyTorch from calculating a gradient as this runs as the weights will not be adjusted during testing
    images = images.to(device)
    y_true = labels.to(device)
    outputs = model(images)
    # the model will return 10 scores per image one for each category, score> means more likely to be that category
    _, y_pred = torch.max(outputs.data, 1)
    # this stores the models highest score (prediciton) in y_pred
    test_acc += (y_pred == y_true).sum().item()
    # this compares the predicted value to the actual category of image
print(f"Test set accuracy = {100 * test_acc/len(test_dataset)} %")
# prints the accuracy of the test in %

num_images = 5
y_true_name = [names[y_true[idx]] for idx in range(num_images)]
# gets the names of the first 5 categories
y_pred_name = [names[y_pred[idx]] for idx in range(num_images)]
# this does the same with the predicted names
title = f"Actual labels: {y_true_name}, Predicted labels: {y_pred_name}"
# sets up for the title
plt.imshow(np.transpose(torchvision.utils.make_grid(images[:num_images].cpu(), nomarlize=True, padding = 1).numpy(), (1, 2, 0)))
# Plots the first 5 images sends them to the CPU as numpy requires CPU operations (1, 2, 0) being matplotlibs expected format
# of height, width, colour channels
plt.title(title)
plt.axis('Off')
plt.show()




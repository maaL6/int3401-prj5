from torch import no_grad
from torch.utils.data import DataLoader

"""
Functions you should use.
Please avoid importing any other functions or modules.
Your code will not pass if the gradescope autograder detects any changed imports
"""
from losses import (digitclassifier_loss, digitconvolution_Loss,
                    languageid_loss, regression_loss)
from torch import movedim, optim, tensor

"""
##################
### QUESTION 1 ###
##################
"""


def train_perceptron(model, dataset):
    """
    Train the perceptron until convergence.
    You can iterate through DataLoader in order to 
    retrieve all the batches you need to train on.

    Each sample in the dataloader is in the form {'x': features, 'label': label} where label
    is the item we need to predict based off of its features.
    """
    with no_grad():
        dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
        is_converged = False

        # Continuously train in epochs until a full pass achieves 100% accuracy without errors
        while not is_converged:
            is_converged = True
            for batch in dataloader:
                batch_features = batch['x']
                batch_label = batch['label']

                # If the predicted label disagrees with ground truth, update weights
                prediction = model.get_prediction(batch_features)
                if prediction != batch_label.item():
                    # Perceptron update rule: w <- w + y * x
                    model.w += batch_label * batch_features
                    is_converged = False


def train_regression(model, dataset):
    """
    Trains the model.

    In order to create batches, create a DataLoader object and pass in `dataset` as well as your required 
    batch size. You can look at PerceptronModel as a guideline for how you should implement the DataLoader

    Each sample in the dataloader object will be in the form {'x': features, 'label': label} where label
    is the item we need to predict based off of its features.

    Inputs:
        model: Pytorch model to use
        dataset: a PyTorch dataset object containing data to be trained on
        
    """
    "*** YOUR CODE HERE ***"
    batch_size = 20
    learning_rate = 0.005
    target_loss = 0.015

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Train iteratively until the average loss across all batches falls below target threshold
    max_epochs = 1000
    for epoch in range(max_epochs):
        total_loss = 0.0
        for batch in dataloader:
            features = batch['x']
            labels = batch['label']

            # Reset gradients before forward pass
            optimizer.zero_grad()

            # Forward pass to compute predictions
            predictions = model(features)

            # Calculate MSE loss
            loss = regression_loss(predictions, labels)

            # Backward pass to compute gradients
            loss.backward()

            # Update model parameters
            optimizer.step()

            total_loss += loss.item()

        # Check average loss across the epoch
        average_loss = total_loss / len(dataloader)
        if average_loss < target_loss:
            break


def train_digitclassifier(model, dataset):
    """
    Trains the model.
    """
    model.train()
    """ YOUR CODE HERE """
    batch_size = 100 
    num_epochs = 10

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)

    for epoch in range(num_epochs):
        for batch in dataloader:
            optimizer.zero_grad()
            loss = digitclassifier_loss(model(batch['x']), batch['label'])
            loss.backward()
            optimizer.step()
        scheduler.step()


def train_languageid(model, dataset):
    """
    Trains the model.

    Note that when you iterate through dataloader, each batch will returned as its own vector in the form
    (batch_size x length of word x self.num_chars). However, in order to run multiple samples at the same time,
    get_loss() and run() expect each batch to be in the form (length of word x batch_size x self.num_chars), meaning
    that you need to switch the first two dimensions of every batch. This can be done with the movedim() function 
    as follows:

    movedim(input_vector, initial_dimension_position, final_dimension_position)

    For more information, look at the pytorch documentation of torch.movedim()
    """
    model.train()
    "*** YOUR CODE HERE ***"
    optimizer = optim.Adam(model.parameters(), lr=0.001)    
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)
    best_acc, best_state = -1.0, None

    for epoch in range(30):       
        for batch in dataloader:
            x = movedim(batch['x'], 0, 1)
            y = batch['label']

            optimizer.zero_grad()
            y_pred = model(list(x))
            loss = languageid_loss(y_pred, y)

            loss.backward()
            optimizer.step()

        _, dev_pred, dev_true = dataset._predict('dev')
        val_acc = sum(int(p == t) for p, t in zip(dev_pred, dev_true)) / len(dev_true)
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)



def Train_DigitConvolution(model, dataset):
    """
    Trains the model.
    """
    """ YOUR CODE HERE """
    model.train()
    batch_size = 10  
    num_epochs = 20

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(num_epochs):
        for batch in dataloader:
            optimizer.zero_grad()
            loss = digitconvolution_Loss(model(batch['x']), batch['label'])
            loss.backward()
            optimizer.step()

from torch import no_grad
from torch.utils.data import DataLoader


"""
Functions you should use.
Please avoid importing any other functions or modules.
Your code will not pass if the gradescope autograder detects any changed imports
"""
from torch import optim, tensor
from losses import regression_loss, digitclassifier_loss, languageid_loss, digitconvolution_Loss
from torch import movedim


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
        "*** YOUR CODE HERE ***"
        finish = False
        while not finish:
            finish = True
            for batch in dataloader:
                x = batch['x']
                y = batch['label']
                pred = model.get_prediction(x)
                if pred.item() != y.item():
                    model.w += y * x
                    finish = False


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
    data = DataLoader(dataset , batch_size = 32 , shuffle = True)
    optimizer = optim.Adam(model.parameters() , lr = 0.01)
    num = 5000
    for i in range(num):
        total_loss = 0.0
        for batch in data:
            x = batch['x']
            y = batch['label']
            pred = model(x)
            loss = regression_loss(pred , y)
            total_loss += loss.item()
            optimizer.zero_grad() # 重置梯度计算
            loss.backward() # 计算梯度
            optimizer.step() # 更新张量
        avg_loss = total_loss / len(data)
        if avg_loss < 0.015:
            break 

def train_digitclassifier(model, dataset):
    """
    Trains the model.
    """
    model.train()
    """ YOUR CODE HERE """
    data = DataLoader(dataset , batch_size = 64 , shuffle = True)
    optimizer = optim.Adam(model.parameters() , lr = 0.01)
    num = 50
    acc_threshold = 0.975

    for i in range(num):
        for batch in data:

            x = batch['x']
            y = batch['label']
            optimizer.zero_grad()
            y_pred = model(x)
            loss = digitclassifier_loss(y_pred , y)
            loss.backward()
            optimizer.step()

        model.eval() # 转换为评估模式
        with no_grad():
            val_acc = dataset.get_validation_accuracy()
        model.train() # 转换为训练模式
        print(f"Epoch {i+1}/{num}: Validation Accuracy = {val_acc:.4f}")

        if val_acc >= acc_threshold:
            break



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
    data = DataLoader(dataset , batch_size = 32 , shuffle = True)
    optimizer = optim.Adam(model.parameters() , lr = 0.001)
    num = 20
    for i in range(num):
        for batch in data:
            x = batch['x']
            y = batch['label']

            x_moved = movedim(x , 1 , 0)
            optimizer.zero_grad()
            y_pred = model(x_moved)
            loss = languageid_loss(y_pred , y)
            loss.backward()
            optimizer.step()
    
    


def Train_DigitConvolution(model, dataset):
    """
    Trains the model.
    """
    """ YOUR CODE HERE """
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(20):
        epoch_loss = 0.0
        for batch in dataloader:
            x, y = batch['x'], batch['label']
            optimizer.zero_grad()
            y_pred = model(x)
            loss = digitconvolution_Loss(y_pred, y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

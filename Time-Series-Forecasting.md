In this example you will learn how to reproduce the original example of [Jang's](https://dns2.asia.edu.tw/~ysho/YSHO-English/2000%20Engineering/PDF/IEE%20Tra%20Sys%20Man%20Cyb23,%20665.pdf) paper on how to forecast chaotic time series.


### Imports
First step is to get the necessary imports, in this case we will import PyTorch and pyANFIS.

```python
>>> import torch
>>> import json
>>>
>>> from pyanfis import ANFIS
```

### Parameters of the ANFIS
The following json will contain all the parameters of the ANFIS. This new way of adding information to the system is explained in [here](https://github.com/VicenteFecedMas/pyanfis/wiki/ANFIS).

```json
{
    "antecedents": {
        "Input 1": {
            "name": "x(t)",
            "range": [0, 2],
            "functions": {
                "Small": {
                    "type": "Gauss",
                    "parameters": {
                        "mean": 0.5,
                        "std": 0.5
                    }
                },
                "Big": {
                    "type": "Gauss",
                    "parameters": {
                        "mean": 1.5,
                        "std": 0.5
                    }
                }
            }
        },
        "Input 2": {
            "name": "x(t-6)",
            "range": [0, 2],
            "functions": {
                "Small": {
                    "type": "Gauss",
                    "parameters": {
                        "mean": 0.5,
                        "std": 0.5
                    }
                },
                "Big": {
                    "type": "Gauss",
                    "parameters": {
                        "mean": 1.5,
                        "std": 0.5
                    }
                }
            }
        },
        "Input 3": {
            "name": "x(t-12)",
            "range": [0, 2],
            "functions": {
                "Small": {
                    "type": "Gauss",
                    "parameters": {
                        "mean": 0.5,
                        "std": 0.5
                    }
                },
                "Big": {
                    "type": "Gauss",
                    "parameters": {
                        "mean": 1.5,
                        "std": 0.5
                    }
                }
            }
        },
        "Input 4": {
            "name": "x(t-18)",
            "range": [0, 2],
            "functions": {
                "Small": {
                    "type": "Gauss",
                    "parameters": {
                        "mean": 0.5,
                        "std": 0.5
                    }
                },
                "Big": {
                    "type": "Gauss",
                    "parameters": {
                        "mean": 1.5,
                        "std": 0.5
                    }
                }
            }
        }
    },
    "rules": {
        "intersection": "larsen",
        "rules_base": [
            "If x(t-18) is Small and x(t-12) is Small and x(t-6) is Small and x(t) is Small then x(t+6) is ...",
            "If x(t-18) is Small and x(t-12) is Small and x(t-6) is Small and x(t) is Big then x(t+6) is ...",
            "If x(t-18) is Small and x(t-12) is Small and x(t-6) is Big and x(t) is Small then x(t+6) is ...",
            "If x(t-18) is Small and x(t-12) is Small and x(t-6) is Big and x(t) is Big then x(t+6) is ...",
            "If x(t-18) is Small and x(t-12) is Big and x(t-6)is Small and x(t) is Small then x(t+6) is ...",
            "If x(t-18) is Small and x(t-12) is Big and x(t-6) is Small and x(t) is Big then x(t+6) is ...",
            "If x(t-18) is Small and x(t-12) is Big and x(t-6) is Big and x(t) is Small then x(t+6) is ...",
            "If x(t-18) is Small and x(t-12) is Big and x(t-6) is Big and x(t) is Big then x(t+6) is ...",
            "If x(t-18) is Big and x(t-12) is Small and x(t-6) is Small and x(t) is Small then x(t+6) is ...",
            "If x(t-18) is Big and x(t-12) is Small and x(t-6) is Small and x(t) is Big then x(t+6) is ...",
            "If x(t-18) is Big and x(t-12) is Small and x(t-6) is Big and x(t) is Small then x(t+6) is ...",
            "If x(t-18) is Big and x(t-12) is Small and x(t-6) is Big and x(t) is Big then x(t+6) is ...",
            "If x(t-18) is Big and x(t-12) is Big and x(t-6) is Small and x(t) is Small then x(t+6) is ...",
            "If x(t-18) is Big and x(t-12) is Big and x(t-6) is Small and x(t) is Big then x(t+6) is ...",
            "If x(t-18) is Big and x(t-12) is Big and x(t-6) is Big and x(t) is Small then x(t+6) is ...",
            "If x(t-18) is Big and x(t-12) is Big and x(t-6) is Big and x(t) is Big then x(t+6) is ..."
        ]
    },
    "consequents": {
        "Output 1": {
            "type": "Takagi-Sugeno",
            "name": "x(t+6)",
            "parameters":{
                "parameters_update": "forward",
                "algorithm": "RLSE"
            }
        }
    }
}
```

To import the data that is about to be loaded into the model, you just need to open the previous json using:
```python
>>> with open('data.json', 'r') as f:
>>>     data = json.load(f)
```


And to load the data into the model:
```python
>>> model = ANFIS(**data) # Remember to put the two asterisks in front of the data that is about to get imported
```

### Creating the training data
The training data will be generated by the chaotic Mackey-Glass differential delay equation:

$$
\dot{x}(t) = 0.2 \cdot \frac{x(t - \tau)}{1 + x(t - \tau)^{10}} - 0.1 \cdot x(t)
$$

using the following code:
```python
>>> ts = 1
>>> numSamples = 1200
>>> tau = 20
>>> x = torch.zeros(numSamples + tau + 1)
>>> x[tau] = 1.2
>>> 
>>> for t in range(tau, numSamples + tau):
>>>     x_dot = 0.2 * x[t - tau] / (1 + (x[t - tau])**10) - 0.1 * x[t]
>>>     x[t + 1] = x[t] + ts * x_dot
```

### Optimizers
To compute the backpropagation update for the antecedent functions, you will need to call `model.parameters()` and pass the parameters to an optimizer, in our case it's an `Adam` optimizer. After this, we will initialise the way in which we will compute the loss, in our case the `MSELoss`.

```python
>>> model_optimizer = torch.optim.Adam(model.parameters(), lr=0.00001)
>>> mse_loss = torch.nn.MSELoss()
```
> [!Important]  
> Remember that if you look at the json containing the data, the consequents will be updated in the forward propagation.

### Training loop

The training loop will look as a normal training loop of PyTorch.

> [!CAUTION]
> If you are using for the input variables names with: spaces, parenthesis or variable names that would not be allowed for python, you will need to input the data as a dictionary, as shown in the example.

```python
>>> n_epochs = 300
>>> epoch_loss = 0
>>> 
>>> for epoch in range(0, n_epochs):
>>>     for i in range(18, len(x)-6):
>>>         model_inputs = {
>>>             "x(t-18)": x[i-18],
>>>             "x(t-12)": x[i-12],
>>>             "x(t-6)": x[i-6],
>>>             "x(t)": x[i],
>>>             "x(t+6)": x[i+6]
>>>             }
>>>         
>>>         output = model(**model_inputs)
>>>         model_loss = mse_loss(output, x[i+6])
>>>         model_loss.backward()
>>>         model_optimizer.step()
>>> 
>>>         epoch_loss += model_loss
>>>         
>>>     epoch_loss = epoch_loss/i
>>>     print(f"Epoch {epoch} mean loss is {epoch_loss}")
>>>     
>>>     if epoch_loss < 0.01:
>>>             print(f"Early stopping with loss equal to {epoch_loss}")
>>>             break
>>>     
>>>     epoch_loss = 0
Epoch 0 mean loss is 0.0005760298226960003
Early stopping with loss equal to 0.0005760298226960003
```

### Evaluation of the model

After training the model, it is time to evaluate its performance with data that it has never seen. 
```python
model.eval()
x_truth = x[18:len(x)-6]
x_test = [model(**{"x(t-18)": x[i-18], "x(t-12)": x[i-12], "x(t-6)": x[i-6],"x(t)": x[i]}).item() for i in range(18, len(x)-6)]
```

```python
import matplotlib.pyplot as plt

plt.plot(x_truth, label="Truth")
plt.plot(x_test, "--", label="Forecast")
plt.legend()
plt.show()
```

![d5f24860-a66e-4f73-a971-8da482cb08c1](https://github.com/user-attachments/assets/c2918882-43c2-4dcf-9137-ab0153272f7a)
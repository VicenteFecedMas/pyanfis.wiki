In this example you will learn how to reproduce the original example of [Jang's](https://dns2.asia.edu.tw/~ysho/YSHO-English/2000%20Engineering/PDF/IEE%20Tra%20Sys%20Man%20Cyb23,%20665.pdf) paper on how to forecast chaotic time series.


### Imports
First step is to get the necessary imports, in this case we will import PyTorch and pyANFIS.

```python
>>> import torch
>>> 
>>> from pyanfis import ANFIS
```

### Parameters of the ANFIS
The following json will contain all the parameters of the ANFIS. This new way of adding information to the system is explained in [here](https://github.com/VicenteFecedMas/pyanfis/wiki/ANFIS).

The parameters are the indicated in 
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

```python
model.create_rules_base([
    "If x(t-18) is Small and x(t-12) is Small and x(t-6) is Small and x(t) is Small",
    "If x(t-18) is Small and x(t-12) is Small and x(t-6) is Small and x(t) is Big",
    "If x(t-18) is Small and x(t-12) is Small and x(t-6) is Big and x(t) is Small",
    "If x(t-18) is Small and x(t-12) is Small and x(t-6) is Big and x(t) is Big",
    "If x(t-18) is Small and x(t-12) is Big and x(t-6)is Small and x(t) is Small",
    "If x(t-18) is Small and x(t-12) is Big and x(t-6) is Small and x(t) is Big",
    "If x(t-18) is Small and x(t-12) is Big and x(t-6) is Big and x(t) is Small",
    "If x(t-18) is Small and x(t-12) is Big and x(t-6) is Big and x(t) is Big",
    "If x(t-18) is Big and x(t-12) is Small and x(t-6) is Small and x(t) is Small",
    "If x(t-18) is Big and x(t-12) is Small and x(t-6) is Small and x(t) is Big",
    "If x(t-18) is Big and x(t-12) is Small and x(t-6) is Big and x(t) is Small",
    "If x(t-18) is Big and x(t-12) is Small and x(t-6) is Big and x(t) is Big",
    "If x(t-18) is Big and x(t-12) is Big and x(t-6) is Small and x(t) is Small",
    "If x(t-18) is Big and x(t-12) is Big and x(t-6) is Small and x(t) is Big",
    "If x(t-18) is Big and x(t-12) is Big and x(t-6) is Big and x(t) is Small",
    "If x(t-18) is Big and x(t-12) is Big and x(t-6) is Big and x(t) is Big"
])
```

```python
ts = 1
numSamples = 1200
tau = 20
x = torch.zeros(numSamples + tau + 1)
x[tau] = 1.2

for t in range(tau, numSamples + tau):
    x_dot = 0.2 * x[t - tau] / (1 + (x[t - tau])**10) - 0.1 * x[t]
    x[t + 1] = x[t] + ts * x_dot
```

```python
model_optimizer = torch.optim.Adam(model.parameters(), lr=0.00001)
mse_loss = torch.nn.MSELoss()
```

```python
n_epochs = 300
epoch_loss = 0

for epoch in range(0, n_epochs):
    for i in range(18, len(x)-6):
        model_inputs = {
            "x(t-18)": x[i-18],
            "x(t-12)": x[i-12],
            "x(t-6)": x[i-6],
            "x(t)": x[i],
            "x(t+6)": x[i+6]
            }
        
        output = model(**model_inputs)
        model_loss = mse_loss(output, x[i+6])
        model_loss.backward()
        model_optimizer.step()

        epoch_loss += model_loss
        
    epoch_loss = epoch_loss/i
    print(f"Epoch {epoch} mean loss is {epoch_loss}")
    
    if epoch_loss < 0.1:
        model_optimizer = torch.optim.Adam(model.parameters(), lr=0.000001)
    if epoch_loss < 0.01:
            print(f"Early stopping with loss equal to {model_loss}")
            break
    
    epoch_loss = 0
```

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



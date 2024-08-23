In this example you will learn how to reproduce the original example of [Jang's]() paper on how to forecast chaotic time series.

```python
from pyanfis import ANFIS
from pyanfis.functions import Gauss

import torch
```

```python
model = ANFIS(num_inputs=4, num_outputs=1, system_type="Takagi-Sugeno", parameters_update="forward")
```

```python
model.inputs["Input 1"].range = 0, 2
model.inputs["Input 1"].name = "x(t)"
model.inputs["Input 1"].functions["Small"] = Gauss(0.5, 0.5)
model.inputs["Input 1"].functions["Big"] = Gauss(1.5, 0.5)

model.inputs["Input 2"].range = 0, 2
model.inputs["Input 2"].name = "x(t-6)"
model.inputs["Input 2"].functions["Small"] = Gauss(0.5, 0.5)
model.inputs["Input 2"].functions["Big"] = Gauss(1.5, 0.5)

model.inputs["Input 3"].range = 0, 2
model.inputs["Input 3"].name = "x(t-12)"
model.inputs["Input 3"].functions["Small"] = Gauss(0.5, 0.5)
model.inputs["Input 3"].functions["Big"] = Gauss(1.5, 0.5)

model.inputs["Input 4"].range = 0, 2
model.inputs["Input 4"].name = "x(t-18)"
model.inputs["Input 4"].functions["Small"] = Gauss(0.5, 0.5)
model.inputs["Input 4"].functions["Big"] = Gauss(1.5, 0.5)

model.outputs["Output 1"].name = "x(t+6)"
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



# PyTorch Deep Learning: Non-Linear Regression & Activation Functions

## Project Overview
Building on my foundational PyTorch linear regression project, this repository demonstrates the implementation of a Multi-Layer Perceptron (MLP) to model non-linear relationships. By predicting delivery times across a wide range of distances (modeling the shift from bike deliveries to car deliveries), the data naturally forms a non-linear curve.

To solve this, I introduced a hidden layer and a **ReLU (Rectified Linear Unit)** activation function, allowing the Neural Network to adapt its trajectory and map complex patterns.

## Core Deep Learning Concepts Mastered
* **Data Normalization (Z-Score):** Implemented standard scaling ($z = \frac{x - \mu}{\sigma}$) on both features and targets. This was critical to prevent exploding gradients and ensure the network converged efficiently.
* **Hidden Layers & Architecture:** Transitioned from a single neuron to a layered architecture using `nn.Sequential(nn.Linear(1, 3), nn.ReLU(), nn.Linear(3, 1))`.
* **Activation Functions:** Utilized `ReLU` to break linearity, enabling the model to learn the "kink" in the delivery time data.
* **Loss & Optimization:** Trained over 5,000 epochs using Mean Squared Error (`nn.MSELoss`) and Stochastic Gradient Descent (`optim.SGD`).

## Results: The Power of ReLU
As seen in the plot below, the model successfully learned the non-linear curve of the dataset, diverging from a simple straight line of best fit.

![Non-Linear Predictions](nonlinear_predictions.png)

## How to Run Locally
1. Clone the repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Run the Jupyter Notebook to view the training loop and visualizations.

---
*Author: Nilesh Singh , Computer Engineer from SDSU*
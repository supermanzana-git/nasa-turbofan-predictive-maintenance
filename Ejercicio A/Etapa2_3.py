import numpy as np  
import matplotlib.pyplot as plt
import random
import pandas as pd

np.random.seed(42) 



def z(x, w):
    """f(x) = Xw"""
    return np.dot(x,w)

def sigmoid(z):
    "Funcion sigmoide = 1/(1+e^-z)"
    return 1 / (1 + np.exp(-z))

def loss(sigmoid,y):
    "Binary cross entropy"
    Loss = 0
    for i in range(len(y)):
        Loss += -y[i] * np.log(sigmoid[i]) - (1 - y[i]) * np.log(1 - sigmoid[i])
    return Loss/len(y)


def gradiente_loss(sigmoid,y,x):
    "Gradiente a partir de el binary cross entropy: dJ/dw = dj/dsigmoid * dsigmoid/dz * dz/dw"
    error = sigmoid-y
    dw = 1/len(y)*np.dot(x.T,error)
    return dw


def gradient_descent_logistico(x,y,w_0,alpha,epochs,imprimir,print_interval=200):
    """
    Optimizacion por gradiente decendiente
    """
    print("Gradiente decendiente - Regresión logistica: ==========================")

    w = w_0
    Loss_history = []  # Para guardar el Loss en cada iteración

    if imprimir:

        print("Iteraciónes de entrenamiento: ==========================")
        print(f"{'Epoch':>6} | {'w0':>10} |{'w1':>10} |{'w2':>10} | {'w3':>10} | {'w3':>10} | {'Loss':>15}")
        print("------+------------+------------+-----------------")

    for i in range(epochs):
        z_1= z(x, w)
        sigmoide = sigmoid(z_1)
        dw= gradiente_loss(sigmoide, y, x)

        #Actualizacion de pesos:  
        w = w - alpha*dw

        Loss = loss(sigmoide, y)   
        Loss_history.append(Loss)  # Guardar Loss

        if ((i+1) % print_interval == 0 or i == 0) and imprimir:
            print(f"{i+1:6d} | {str(np.round(w[0], 4)):>10} | {str(np.round(w[1], 4)):>10} | {str(np.round(w[2], 4)):>10} | {str(np.round(w[3], 4)):>10} | {str(np.round(w[4], 4)):>10} | {Loss:15.4f}")

    print("Entrenamiento completado: ==========================")
    print(f"Modelo final: w0 = {np.round(w[0], 4)}, w1 = {np.round(w[1], 4)}, w2 = {np.round(w[2], 4)}, w3 = {np.round(w[3], 4)}, w4 = {np.round(w[4], 4)}")
    return w, Loss_history


# 2,1 Variable objetivo binaria

# Datos:
df = pd.read_csv("Ejercicio A/Precio_de_vivienda.csv")
y = np.array(df.iloc[:, -1].values)

y_bin = (y>200000).astype(int)  # Variable binaria: 1 si el precio es mayor a 200,000, 0 en caso contrario
print("================= Pregunts 2.1 . Dataset ==========================")
print("Y_bin:", y_bin)


# Valores iniciales: 

w_0 = np.zeros(5)
LR = 0.01
epochs = 3000


#2.3.6 (MODELO COMPLETO):

X = df.iloc[:, 0:-1].values

# Variables normalizadas.
# Guardar media y desviación estándar de X para normalizar predicciones después
x_mean = np.mean(X, axis=0)
x_std = np.std(X, axis=0)
x_norm = (X - x_mean) / x_std

x_norm = np.column_stack([np.ones(len(x_norm)), x_norm]) 


#Llamar a la funcion de gradiente descendiente:
print("\n================= Pregunta 2.3.6 Multivariable ==========================")

w_final, Loss_history = gradient_descent_logistico(x_norm, y_bin, w_0, LR, epochs, imprimir=True)

#Imprimir Valores finales: 
print(f"\nModelo final (Gradiente Descendiente):")
print(f"w0 = {np.round(w_final[0], 4)}, w1 = {np.round(w_final[1], 4)}, w2 = {np.round(w_final[2], 4)}, w3 = {np.round(w_final[3], 4)}, w4 = {np.round(w_final[4], 4)}")

## Calcular Y final para ver accuracy
z_final = z(x_norm, w_final)
y_pred_prob = sigmoid(z_final)
y_pred = (y_pred_prob >= 0.5).astype(int)

Accuracy = 0
TP = 0
TN = 0
FP = 0
FN = 0
for i in range(len(y_pred)):
    Accuracy += (y_pred[i] == y_bin[i])
    if y_pred[i] == 1 and y_bin[i] == 1:
        TP += 1
    elif y_pred[i] == 0 and y_bin[i] == 0:
        TN += 1
    elif y_pred[i] == 1 and y_bin[i] == 0:
        FP += 1
    elif y_pred[i] == 0 and y_bin[i] == 1:
        FN += 1


print("\n================= Pregunta 2.3.7 Matriz de confusión ==========================")
Accuracy = Accuracy / len(y_pred)
print(f"Accuracy del modelo: {np.round(Accuracy*100, 2)}%")
print(f"TP: {TP}, TN: {TN}, FP: {FP}, FN: {FN}")

# Matriz de Confusión - Formato bonito
print("\n" + "="*50)
print("MATRIZ DE CONFUSIÓN")
print("="*50)
print(f"\n{'':15} {'Predicción':^30}")
print(f"{'':15} {'Estándar':>15} {'Premium':>15}")
print("-"*50)
print(f"{'Verdadero':>15} {TN:>15} {FP:>15}")
print(f"{'Estándar':>15} {'':<15} {'':<15}")
print("-"*50)
print(f"{'Verdadero':>15} {FN:>15} {TP:>15}")
print(f"{'Premium':>15} {'':<15} {'':<15}")
print("="*50)

print("\n================= Pregunta 2.3.8 Prediccion ==========================")

x_pred = [175,4,8,6]
x_pred_norm = (x_pred - x_mean) / x_std
x_pred_norm = np.insert(x_pred_norm, 0, 1) 

z_pred = z(x_pred_norm, w_final)
P_premium_pred = sigmoid(z_pred)

print("Con estos datos la probabilidad que sea una vivienda premium es de:", np.round(P_premium_pred*100, 2), "%")

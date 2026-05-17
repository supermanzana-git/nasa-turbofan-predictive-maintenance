import numpy as np
import matplotlib.pyplot as plt
import random
import pandas as pd
np.random.seed(42) 



def z(x, w, b):
    """f(x) = wx + b"""
    return w * x + b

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
    dw = 0
    db = 0
    for i in range(len(y)):
        dw += (sigmoid[i] - y[i]) * x[i]
        db += (sigmoid[i] - y[i])
    return dw, db


def gradient_descent_logistico(x,y,w_0,b_0,alpha,epochs,imprimir,print_interval=200):
    """
    Optimizacion por gradiente decendiente
    """
    print("Gradiente decendiente - Regresión logistica: ==========================")

    w = w_0
    b = b_0
    Loss_history = []  # Para guardar el MSE en cada iteración

    if imprimir:

        print("Iteraciónes de entrenamiento: ==========================")
        print(f"{'Epoch':>6} | {'w':>10} |{'b':>10}  {'Loss':>15}")
        print("------+------------+------------+-----------------")

    for i in range(epochs):
        z_1= z(x, w, b)
        sigmoide = sigmoid(z_1)
        dw, db = gradiente_loss(sigmoide, y, x)

        #Actualizacion de pesos:  
        w = w - alpha*dw
        b = b - alpha*db

        Loss = loss(sigmoide, y)   
        Loss_history.append(Loss)  # Guardar Loss

        if ((i+1) % print_interval == 0 or i == 0) and imprimir:
            print(f"{i+1:6d} | {str(np.round(w, 4)):>10} | {str(np.round(b, 4)):>10} |  {Loss:15.4f}")

    print("Entrenamiento completado: ==========================")
    print(f"Modelo final: w = {np.round(w, 4)}, b = {np.round(b, 4)}")
    return w, b, Loss_history


# 2,1 Variable objetivo binaria

# Datos:
df = pd.read_csv("Ejercicio A/Precio_de_vivienda.csv")
y = np.array(df.iloc[:, -1].values)

y_bin = (y>200000).astype(int)  # Variable binaria: 1 si el precio es mayor a 200,000, 0 en caso contrario
print("================= Pregunts 2.1 . Dataset, ¿Esta balanceado? ==========================")
print("Y_bin:", y_bin)

prop_premium = 0
prop_est = 0
for i in range(len(y_bin)):
    if y_bin[i] == 1:
        prop_premium += 1
    else:
        prop_est += 1

print("Viviendas premium:", prop_premium , " Proporcion:", np.round(prop_premium/len(y_bin)*100,2), "%")
print("Viviendas estándar:", prop_est , " Proporcion:", np.round(prop_est/len(y_bin)*100,2), "%")

# Valores iniciales: 

w_0 = 0
b_0 = 0
LR = 0.01
epochs = 2000


#2.2 2 (AREA):

x_1 = df.iloc[:, 0].values

# Variables normalizadas.
# Guardar media y desviación estándar de X para normalizar predicciones después
x_mean_1 = np.mean(x_1)
x_std_1 = np.std(x_1)
x_norm_1 = (x_1 - x_mean_1) / x_std_1


#Llamar a la funcion de gradiente descendiente:
print("\n================= Pregunta 2.2.2 . Area (x2) ==========================")

w_final, b_final, Loss_history = gradient_descent_logistico(x_norm_1, y_bin, w_0, b_0, LR, epochs, imprimir=True)

#Imprimir Valores finales: 
print(f"\nModelo final (Gradiente Descendiente):")
print(f"w = {np.round(w_final, 4)}, b = {np.round(b_final, 4)}")

## Calcular Y final para ver accuracy
z_final = z(x_norm_1, w_final, b_final)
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


#===================================================0
#2.2 3 (Habitaciónes):

x_2 = df.iloc[:, 1].values

# Variables normalizadas.
# Guardar media y desviación estándar de X para normalizar predicciones después
x_mean_2 = np.mean(x_2)
x_std_2 = np.std(x_2)
x_norm_2 = (x_2 - x_mean_2) / x_std_2


#Llamar a la funcion de gradiente descendiente:
print("\n================= Pregunta 2.2.3. Habitaciones (x3) ==========================")

w_final, b_final, Loss_history = gradient_descent_logistico(x_norm_2, y_bin, w_0, b_0, LR, epochs, imprimir=True)

#Imprimir Valores finales: 
print(f"\nModelo final (Gradiente Descendiente):")
print(f"w = {np.round(w_final, 4)}, b = {np.round(b_final, 4)}")

## Calcular Y final para ver accuracy
z_final = z(x_norm_2, w_final, b_final)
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


#===================================================0
#2.2 4 (Antiguedad):

x_3 = df.iloc[:, 2].values

# Variables normalizadas.
# Guardar media y desviación estándar de X para normalizar predicciones después
x_mean_3 = np.mean(x_3)
x_std_3 = np.std(x_3)
x_norm_3 = (x_3 - x_mean_3) / x_std_3


#Llamar a la funcion de gradiente descendiente:
print("\n================= Pregunta 2.2.4. Antiguedad (x4) ==========================")

w_final, b_final, Loss_history = gradient_descent_logistico(x_norm_3, y_bin, w_0, b_0, LR, epochs, imprimir=True)

#Imprimir Valores finales: 
print(f"\nModelo final (Gradiente Descendiente):")
print(f"w = {np.round(w_final, 4)}, b = {np.round(b_final, 4)}")

## Calcular Y final para ver accuracy
z_final = z(x_norm_3, w_final, b_final)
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

#===================================================0
#2.2 5 (Distancia):

x_4 = df.iloc[:, 3].values

# Variables normalizadas.
# Guardar media y desviación estándar de X para normalizar predicciones después
x_mean_4 = np.mean(x_4)
x_std_4 = np.std(x_4)
x_norm_4 = (x_4 - x_mean_4) / x_std_4


#Llamar a la funcion de gradiente descendiente:
print("\n================= Pregunta 2.2.5. Distancia (x5) ==========================")

w_final, b_final, Loss_history = gradient_descent_logistico(x_norm_4, y_bin, w_0, b_0, LR, epochs, imprimir=True)

#Imprimir Valores finales: 
print(f"\nModelo final (Gradiente Descendiente):")
print(f"w = {np.round(w_final, 4)}, b = {np.round(b_final, 4)}")

## Calcular Y final para ver accuracy
z_final = z(x_norm_4, w_final, b_final)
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

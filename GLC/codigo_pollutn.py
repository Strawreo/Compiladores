import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error as mse
from matplotlib import pyplot as plt

def acf_plot(data,lags):
    values=[]
    for i in range((lags)):
        values.append(data.autocorr(i))
    plt.plot(np.zeros_like(values))
    plt.plot(np.ones_like(values)*1.96*(1/np.sqrt(len(data))))
    plt.plot(np.ones_like(values)*(-1.96)*(1/np.sqrt(len(data))))
    plt.bar(range(lags),values,width=0.4)
    plt.title('Autocorrelation Plot')
    plt.xlabel('Lags')
    plt.ylabel('Autocorrelation')
    plt.show()

trainSplit = 0.6 # Usado para treinar o modelo
validSplit= 0.2  #Verificar se o modelo é adequado

dataset = np.loadtxt('pollutn.txt')

trainSize = int(np.floor(trainSplit*len(dataset)))
validSize = int(np.floor(validSplit*len(dataset)))

maxData = np.max(dataset[0:trainSize])
minData = np.min(dataset[0:trainSize])
ndataset  = (dataset  - minData)/(maxData-minData)

datasetSeries = pd.Series(ndataset)
acf_plot(datasetSeries,40)
dimension = 30
stepahead = 1


bestValue = 10**10
model=0
erroBar = []

for dim in range(1,dimension+1,1):

    datasetShifted = pd.concat([datasetSeries.shift(i) for i in range(dim+stepahead) ],axis=1)
    train = (datasetShifted.iloc[dim:trainSize,1:])
    train = np.hstack((train,np.ones_like(train.iloc[:,0].values.reshape(len(train),1))))
    trainTarget = (datasetShifted.iloc[dim:trainSize,0])

    valid = datasetShifted.iloc[trainSize:(validSize+trainSize),1:]
    valid=np.hstack((valid,np.zeros_like(valid.iloc[:,0].values.reshape(len(valid),1))))
    validTarget = datasetShifted.iloc[trainSize:(validSize+trainSize),0]

    test = datasetShifted.iloc[(validSize+trainSize):,1:]
    test= np.hstack((test,np.ones_like(test.iloc[:,0].values.reshape(len(test),1))))
    testTarget = datasetShifted.iloc[(validSize+trainSize):,0]


    X_inv = np.linalg.pinv(train)
    coefs = X_inv.dot(trainTarget)

    predVal = coefs.dot(valid.T)
    erro = mse(predVal,validTarget)

    erroBar.append(erro)
    if(erro<bestValue):
        bestValue=erro
        model=coefs
        test_aux = test
        testTarget_aux = testTarget


plt.bar(range(1,dimension+1,1),erroBar)
plt.xlabel('Dimension')
plt.ylabel('MSE Validation')
plt.show()


predTest = model.dot(test_aux.T)

mse_test = mse(predTest,testTarget_aux)

plt.plot(predTest)
plt.plot(testTarget_aux.values)
plt.legend(['Previsões','Valor Real'])
plt.show()
plt.plot(datasetSeries)
plt.legend(['Pollution time series'])
plt.show()

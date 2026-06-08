import os
import cv2
import numpy as np
from tensorflow.keras.utils import to_categorical
from keras.layers import  MaxPooling2D
from keras.layers import Dense, Dropout, Activation, Flatten
from keras.layers import Convolution2D
from keras.models import Sequential
from keras.models import model_from_json
import pickle
from sklearn.model_selection import train_test_split

# Non-Binary Image Classification using Convolution Neural Networks

path = 'Dataset'

X = []
Y = []

for root, dirs, directory in os.walk(path):         # reading folders
    for j in range(len(directory)):                  # reading images
        name = os.path.basename(root)                  # folder name
        if 'Thumbs.db' not in directory[j]:             
            img = cv2.imread(root+"/"+directory[j])      # read image
            img = cv2.resize(img, (64,64))               # resize to fixed size
            im2arr = np.array(img)
            im2arr = im2arr.reshape(64,64,3)
            X.append(im2arr)                                # store image
            lbl = 0                                      # default Normal
            if name == 'Plaque':
                lbl = 1                                  # Plaque = 1
            Y.append(lbl)
            print(name+" "+root+"/"+directory[j]+" "+str(lbl))
        
X = np.asarray(X)
Y = np.asarray(Y)
print(Y)

X = X.astype('float32')             # convert datatype
X = X/255                            # scale (0–255 → 0–1)
    
test = X[3]
cv2.imshow("aa",test)
cv2.waitKey(0)
indices = np.arange(X.shape[0])
np.random.shuffle(indices)
X = X[indices]
Y = Y[indices]
# one-hot encoding -> way to convert categorical data(non-numeric) into a numerical format that ML model can understand
Y = to_categorical(Y)                 
np.save('model/X.txt',X)
np.save('model/Y.txt',Y)

X = np.load('model/X.txt.npy')
Y = np.load('model/Y.txt.npy')
print(Y)
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2)   #80% → Training 20% → Testing

if os.path.exists('model/model.json'):
    with open('model/model.json', "r") as json_file:
        loaded_model_json = json_file.read()
        classifier = model_from_json(loaded_model_json)
    json_file.close()    
    classifier.load_weights("model/model_weights.h5")
    classifier._make_predict_function()      
else:
    #This is the starting point of CNN,You are creating a neural network model
    classifier = Sequential()
    #This is CNN layer,Detects edges, textures, patterns
    classifier.add(Convolution2D(32, 3, 3, input_shape = (64, 64, 3), activation = 'relu'))  
    #Reduces image size   
    classifier.add(MaxPooling2D(pool_size = (2, 2)))
    #Learns more complex features
    classifier.add(Convolution2D(32, 3, 3, activation = 'relu'))
    #Second Pooling Layer
    classifier.add(MaxPooling2D(pool_size = (2, 2)))
    #Converts 2D → 1D
    classifier.add(Flatten())
    #Decision making layer
    classifier.add(Dense(output_dim = 256, activation = 'relu'))
    #Final prediction:Plaque or Normal
    #Softmax:It converts raw outputs into probabilities. 80-20
    classifier.add(Dense(output_dim = Y.shape[1], activation = 'softmax'))
    print(classifier.summary())
    #Optimizer → improves learning, Loss → measures error, Accuracy → performance
    classifier.compile(optimizer = 'adam', loss = 'categorical_crossentropy', metrics = ['accuracy'])
    #Takes training images (X_train),Predicts output,Compares with actual (y_train),Calculates error,Updates weights Repeats 10 times
    hist = classifier.fit(X_train, y_train, batch_size=16, epochs=10, shuffle=True, verbose=2, validation_data=(X_test,y_test))
    #Saves trained model for future use
    classifier.save_weights('model/model_weights.h5')            
    model_json = classifier.to_json()
    #Saves the model architecture into a file
    with open("model/model.json", "w") as json_file:
        json_file.write(model_json)
    json_file.close()    
    f = open('model/history.pckl', 'wb')
    pickle.dump(hist.history, f)
    f.close()
    

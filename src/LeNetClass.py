import numpy as np
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Activation, Flatten, Dense, Dropout, Input

from keras import backend as K


class LeNet:
    @staticmethod
    def build(width, height, depth, classes):
        # initialize the model
        model = Sequential()
        inputShape = (height, width, depth)

        # if we are using "channels first", update the input shape
        if (K.image_data_format() == "channels_first"):
            inputShape = (depth, height, width)
        
        model.add(Input(shape=inputShape))
        # first set of CONV => RELU => POOL layers
        # 20 filters or kernels, kernel size of 5x5, 
        model.add(Conv2D(20, (5, 5), padding="same"))
        model.add(Activation("relu"))
        # takes the largest of (2,2), and each stride of (2,2)
        model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))

        # second set of CONV => RELU => POOL layers
        model.add(Conv2D(50, (5, 5), padding="same"))
        model.add(Dropout(0.2))
        model.add(Activation("relu"))
        model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))


        # first (and only) set of FC => RELU layers
        # FC - fully connected layer. classical non-spacial neural network layer. each of which connected to the flattened vector.
        model.add(Flatten())
        model.add(Dense(500))
        model.add(Dropout(0.2)) # randomly sets 20% of neurons from Dense layer to zero
        model.add(Activation("relu"))

        # softmax classifier
        model.add(Dense(classes)) # 96 neurons exactly. 
        model.add(Activation("softmax")) 

        # return the constructed network architecture
        return model
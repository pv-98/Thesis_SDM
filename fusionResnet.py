from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Dense, Flatten, Concatenate
from tensorflow.keras.models import Model
import os
import tensorflow as tf


class ResNetFusionModel(tf.keras.Model):
    def __init__(self, input_shape=(512, 512, 3), train_resnet=True):
        super(ResNetFusionModel, self).__init__()
        self.resnet_model = ResNet50(weights='imagenet', include_top=False, input_shape=input_shape)
        self.resnet_model.trainable = train_resnet
        self.numeric_model = tf.keras.Sequential([
            Dense(256, activation='relu'),
            Dense(512, activation='relu'),
            Dense(1024, activation='relu'),
        ])
        self.resnet_fc_layer = Dense(2048, activation='relu')
        self.numeric_fc_layer = Dense(1024, activation='relu')
        self.concat_layer = Concatenate()
        self.output_layer = Dense(1, activation='sigmoid')

    def call(self, inputs):
        image_input, numeric_input = inputs
        
        resnet_output = self.resnet_model(image_input)
        resnet_output = Flatten()(resnet_output)
        resnet_output = self.resnet_fc_layer(resnet_output)

        numeric_output = self.numeric_model(numeric_input)
        numeric_output = Flatten()(numeric_output)
        numeric_output = self.numeric_fc_layer(numeric_output)

        fusion_output = self.concat_layer([resnet_output, numeric_output])
        output = self.output_layer(fusion_output)

        return output




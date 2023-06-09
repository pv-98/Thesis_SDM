from tensorflow import keras
import numpy as np


class DataFeederTest(keras.utils.Sequence):
    def __init__(self,input_shape, batch_size=8):
        self.batch_size = batch_size
        self.input_shape = input_shape
        self.on_epoch_end()

    def __getitem__(self, index):
        image_data = np.zeros((self.batch_size, *self.input_shape), dtype=np.float32)
        numeric_data = np.random.rand(self.batch_size, 10, 1)
        label = np.random.random(size=(self.batch_size,1))

        return [image_data,numeric_data], label

    def on_epoch_end(self):
        pass

    def __len__(self):
        return 100  # Total number of batches


if __name__ == '__main__':
    batch_size = 4
    input_shape = (256,256,3)
    gen = DataFeederTest(input_shape=input_shape,batch_size=batch_size)
    data, label = gen.__getitem__(1)
    print(len(data), label.shape)

    # print(data[0].shape, data[1].shape)

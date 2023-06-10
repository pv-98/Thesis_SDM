from tensorflow import keras
import os
import sys
import random
import math
import numpy as np
import cv2
import imageio
import matplotlib.pyplot as plt
import pandas as pd

class DataFeederTest(keras.utils.Sequence):
    def __init__(self, main_folder, countries, batch_size=30, image_size=256,csv_file=None):
        self.main_folder = main_folder
        self.countries = countries
        self.batch_size = batch_size
        self.image_size = image_size
        self.flip_dir = 0
        self.ids = self.collect_image_ids()
        self.on_epoch_end()
        self.csv_data = pd.read_csv(csv_file) if csv_file else None

    def collect_image_ids(self):
        ids = []
        for country in self.countries:
            country_folder = os.path.join(self.main_folder, country)
            for folder_name in os.listdir(country_folder):
                folder_path = os.path.join(country_folder, folder_name)
                if os.path.isdir(folder_path):
                    image_files = os.listdir(folder_path)
                    image_ids = [os.path.join(folder_path, img_file) for img_file in image_files]
                    ids.extend(image_ids)
        #print(ids)
        return ids

    def __load__(self, file_name):
        #if os.path.basename(file_name).startswith("sentinel2_rgb"):
        image = imageio.imread(file_name)
        
        #image = cv2.resize(image, (self.image_size, self.image_size),interpolation=cv2.INTER_LINEAR)
            
            #print(image.shape)
            #image = image.astype(np.float32) / 255
        #image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) /255
        return image
        


    def __getitem__(self, index):
        if (index + 1) * self.batch_size > len(self.ids):
            self.batch_size = len(self.ids) - index * self.batch_size

        files_batch = self.ids[index * self.batch_size: (index + 1) * self.batch_size]

        images = []
        numeric_data=[]
        labels=[]
        for file_name in files_batch:
            print(file_name)
            
                
            image = self.__load__(file_name)
            images.append(image)
            if self.csv_data is not None:
                folder_name = os.path.basename(os.path.dirname(file_name))
                row = self.csv_data[self.csv_data['id'] == folder_name]
                for _, row1 in row.iterrows():
                    label=row1["frog_count"]
                    labels.append(label)
                    numeric_data.append(row1.values.flatten())
                    print(numeric_data)


        images = np.array(images, dtype=object)
        labels=np.array(labels)
        numeric_data = np.array(numeric_data)

        return [images, numeric_data], labels

    def rotate_image(self, image, angle):
        image_center = tuple(np.array(image.shape[1::-1]) / 2)
        rot_mat = cv2.getRotationMatrix2D(image_center, angle, 1.0)
        result = cv2.warpAffine(image, rot_mat, image.shape[1::-1], flags=cv2.INTER_LINEAR)
        return result

    def on_epoch_end(self):
        random.shuffle(self.ids)

    def __len__(self):
        return int(np.ceil(len(self.ids) / float(self.batch_size)))


if __name__ == '__main__':
    image_size = 256
    main_folder = "Sentinel_2"
    countries = ["australia", "costarica_new2", "southafrica"]
    batch_size = 5
    csv_file = "Sentinel_2/preprocessed_updated1_combined_terraclimate.csv"

    gen = DataFeederTest(main_folder, countries, batch_size=batch_size, image_size=image_size, csv_file=csv_file)
    x,numeric_data = gen.__getitem__(1)
    for image in x:
        print(image.shape)

    print(x.shape)
    print(numeric_data.shape)

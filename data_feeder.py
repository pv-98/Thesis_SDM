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
from sklearn.preprocessing import MinMaxScaler

class DataFeederTest(keras.utils.Sequence):
    def __init__(self, main_folder, countries, batch_size=30, image_size=512, csv_file=None, train_split=0.8, is_train=True):
        self.main_folder = main_folder
        self.countries = countries
        self.batch_size = batch_size
        self.image_size = image_size
        self.flip_dir = 0
        self.ids = self.collect_image_ids()
        self.csv_data = pd.read_csv(csv_file) if csv_file else None
        self.train_split = train_split
        self.filtered_ids = self.filter_image_ids()
        self.image_scaler=MinMaxScaler()
        self.numeric_scaler = MinMaxScaler()
        self.on_epoch_end()
        self.is_train=is_train

    def collect_image_ids(self):
        ids = []
        for country in self.countries:
            country_folder = os.path.join(self.main_folder, country)
            for folder_name in os.listdir(country_folder):
                folder_path = os.path.join(country_folder, folder_name)
                if os.path.isdir(folder_path):
                    image_files = os.listdir(folder_path)
                    for file in image_files:
                        if "sentinel2_rgb" in file:
                            image_ids = os.path.join(folder_path, file)
                            ids.append(image_ids)
        return ids

    def filter_image_ids(self):
        filtered_ids = []
        if self.csv_data is not None:
            for file_name in self.ids:
                folder_name = os.path.basename(os.path.dirname(file_name))
                if folder_name in self.csv_data['id'].values:
                    filtered_ids.append(file_name)
        else:
            filtered_ids = self.ids
        print(len(filtered_ids))
        return filtered_ids
    
    def split_train_test_ids(self):
        random.shuffle(self.filtered_ids)
        train_len = int(len(self.filtered_ids) * self.train_split)
        train_ids = self.filtered_ids[:train_len]
        test_ids = self.filtered_ids[train_len:]
        print(f'train length {len(train_ids)}')
        print(f'test length {len(test_ids)}')
        return train_ids, test_ids

    def __load__(self, file_name):
        image = imageio.imread(file_name)
        
        image = cv2.normalize(image, None, 0, 1.0,
cv2.NORM_MINMAX, dtype=cv2.CV_32F)
        return image
    
    def normalize_numeric_data(self, numeric_data):
        normalized_data = self.numeric_scaler.fit_transform(numeric_data)
        return normalized_data

    def __getitem__(self, index):
        #print("in getitem")
        
        if self.is_train:
            filtered_ids = self.train_ids
            #print(f'in fn train{len(filtered_ids)}')
        else:
            filtered_ids = self.test_ids
            #print(f'in fn test{len(filtered_ids)}')
        #print("after if")
            
        if (index + 1) * self.batch_size > len(self.filtered_ids):
            self.batch_size = len(self.filtered_ids) - index * self.batch_size

        files_batch = self.filtered_ids[index * self.batch_size: (index + 1) * self.batch_size]

        images = []
        numeric_data = []
        labels = []

        for file_name in files_batch:
            image = self.__load__(file_name)
            image = cv2.resize(image, (self.image_size, self.image_size))
            #print(image)
            #if image.dtype == np.float64:
                #image = (image * 255).astype(np.uint8)
            images.append(image)
            #print(file_name)

            if self.csv_data is not None:
                folder_name = os.path.basename(os.path.dirname(file_name))
                row = self.csv_data[self.csv_data['id'] == folder_name]
                if not row.empty:
                    for _, row1 in row.iterrows():
                        label = row1["frog_count"]
                        labels.append(label)
                        column_values = row1[["pdsi","pet","ppt","q","soil","tmax","tmin","vap","vpd","ws"]].values
                        numeric_data.append(column_values)

        images = np.array(images, dtype=object)
        labels = np.array(labels)
        numeric_data = np.array(numeric_data)
        normalized_numeric_data = self.normalize_numeric_data(numeric_data)
        #print(normalized_numeric_data)

        return [images, normalized_numeric_data], labels

    def rotate_image(self, image, angle):
        image_center = tuple(np.array(image.shape[1::-1]) / 2)
        rot_mat = cv2.getRotationMatrix2D(image_center, angle, 1.0)
        result = cv2.warpAffine(image, rot_mat, image.shape[1::-1], flags=cv2.INTER_LINEAR)
        return result

    def on_epoch_end(self):
        self.train_ids, self.test_ids = self.split_train_test_ids()
        random.shuffle(self.train_ids)
        random.shuffle(self.test_ids)

    def __len__(self,is_train=True):
        if is_train:
            return int(np.ceil(len(self.train_ids) / float(self.batch_size)))
        else:
            return int(np.ceil(len(self.test_ids) / float(self.batch_size)))


if __name__ == '__main__':
    image_size = 512
    main_folder = "Sentinel_2"
    countries = ["australia", "costarica_new2", "southafrica"]
    batch_size = 5
    csv_file = "Sentinel_2/preprocessed_with0_values.csv"
    train_split = 0.8
    input_shape = (512, 512, 3)

    gen_train = DataFeederTest(main_folder, countries, batch_size=batch_size, image_size=image_size, csv_file=csv_file,train_split=train_split, is_train=True)
    gen_test = DataFeederTest(main_folder, countries, batch_size=batch_size, image_size=image_size, csv_file=csv_file,train_split=train_split, is_train=False)

    x_train, label = gen_train.__getitem__(1)
    x_test, numeric_data_test = gen_test.__getitem__(1)
    print(len(x_train), label.shape)
    for image in x_train[0]:
        print(image.shape)

    print(x_train[0].shape, x_train[1].shape)

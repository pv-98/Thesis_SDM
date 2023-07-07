
from tensorflow import keras
import os
import sys
import random
import math
import numpy as np
import cv2
import pandas as pd
import imageio.v2 as imageio
from scipy.ndimage.filters import gaussian_filter 
from sklearn.preprocessing import MinMaxScaler, Normalizer


class DataFeeder(keras.utils.Sequence):
    def __init__(self, ids, path, batch_size=8, image_size=128):
        self.ids = ids
        self.imagepath = path
        self.csvpath =  os.path.join(path,'updated_reduced.csv')
        self.covariatesDf = pd.read_csv(self.csvpath)
        self.batch_size = batch_size
        self.image_size = image_size
        self.covscale = MinMaxScaler()
        # self.on_epoch_end()
    
    def __load__(self, filepath):
        image = imageio.imread(filepath)
        image = cv2.normalize(image, None, 0, 1.0, cv2.NORM_MINMAX, dtype=cv2.CV_32F)
        image = cv2.resize(image, (self.image_size, self.image_size))
        return image
    
    def __getitem__(self, index):
        if(index+1)*self.batch_size > len(self.ids):
            self.batch_size = len(self.ids) - index*self.batch_size
        
        files_batch = self.ids[index*self.batch_size : (index+1)*self.batch_size]
        
        images = []
        covariates = []
        labels  = []
        processed_ids =set() # keep track of ids
        
        for id_name in files_batch:
            
                
                
            country = DataFeeder.getCountry(id_name.split('_')[2])
            # print(country)
            imagepath, imagename = DataFeeder.getRgbFile(self.imagepath, country, id_name)
            image = self.__load__(imagepath)
            # print(image.max(), image.min())


            images.append(image)
            covariatesrow = self.covariatesDf[self.covariatesDf['id']==id_name]
            covariatesrow = covariatesrow.head(1) 
            labels.append(covariatesrow['frog_count'].values[0])
            #labels = np.array(labels).reshape(-1, 1)
            #print(labels)
            covariate = covariatesrow[["pdsi","pet","ppt","q","soil","tmax","tmin","vap","vpd","ws"]]
            covariate = np.array(covariate)
            # print(covariate.shape)
            covariate = self.normalizeData(covariate)
            covariates.append(covariate)
            
        

        images = np.array(images, dtype=np.float32)
        # print(images.shape)
        labels = np.array(labels, dtype=np.float32)
        labels_array = labels.reshape(-1, 1)
        #print(labels_array.shape)
        covariates = np.array(covariates, dtype=np.float32)
        # print(covariates.shape)
        
        return [images,covariates], labels_array
    
    def normalizeData(self, data):
        return self.covscale.fit_transform(data.reshape(-1, 1))

    @staticmethod
    def getCountry(code):
        if code=='aus':
            return 'australia'
        elif code=='sa':
            return 'southafrica'
        else:
            return 'costarica_new2'

    @staticmethod
    def getRgbFile(path, country, id_name):
        filename = id_name.replace("cropped_images", "sentinel2_rgb")
        return os.path.join(path, country, id_name, filename+'.tif'), filename
    
    def on_epoch_end(self):
        random.shuffle(self.ids)
    
    def __len__(self):
        return int(np.ceil(len(self.ids)/float(self.batch_size)))


def datafeeder(path, train_split,batch_size, image_size, skipdata='missing.csv'):
    csv_data = pd.read_csv(os.path.join(path,'updated_reduced.csv'))
    missing_data = pd.read_csv(skipdata)
    missing_data = list(missing_data['0'])
    image_id = list(csv_data['id'])
    image_id = [x for x in image_id if x not in missing_data]
    random.shuffle(image_id)
    # print(len(image_id))

    train_ids = image_id[:int(len(image_id)*train_split)]
    test_ids = image_id[int(len(image_id)*train_split):]
    # print(len(train_ids), len(test_ids))
    train_feeder = DataFeeder(ids=train_ids, path=path, batch_size=batch_size, image_size=image_size)
    test_feeder = DataFeeder(ids=test_ids, path=path, batch_size=batch_size, image_size=image_size)
    
    return train_feeder, test_feeder



if __name__=='__main__':
    hyperparameters = {
        "dataset_path":'Sentinel_2',
        "train_split":1,
        "batch_size": 2,
        "input_shape": (512, 512, 3),
        "epochs": 10,
        "save_weight_epoch": 1
    }
    train_feeder, test_feeder = datafeeder(path=hyperparameters['dataset_path'], 
                                               train_split=hyperparameters['train_split'], 
                                               batch_size=hyperparameters['batch_size'], 
                                               image_size=hyperparameters['input_shape'][0])


    [x1, x2],y = train_feeder.__getitem__(0)
    print(x1.shape, x2.shape, y.shape)
    # print(x2)
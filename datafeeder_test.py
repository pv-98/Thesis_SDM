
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
        self.csvpath =  os.path.join(path,'test_data_terraclimate_final.csv')
        self.covariatesDf = pd.read_csv(self.csvpath)
        self.batch_size = batch_size
        self.image_size = image_size
        self.covscale = MinMaxScaler()
        # self.on_epoch_end()
    
    def __load__(self, filepath):
        image = imageio.imread(filepath)
        image = cv2.normalize(image, None, 0, 1.0, cv2.NORM_MINMAX, dtype=cv2.CV_32F)
        image = cv2.resize(image, (self.image_size, self.image_size))
        if len(image.shape) == 2:  # Check if the image is grayscale
            image = np.expand_dims(image, axis=-1)  # Add channel dimension
            image = np.repeat(image, 3, axis=-1)
        return image
    
    def __getitem__(self, index):
        if(index+1)*self.batch_size > len(self.ids):
            self.batch_size = len(self.ids) - index*self.batch_size
        
        files_batch = self.ids[index*self.batch_size : (index+1)*self.batch_size]
        
        images = []
        covariates = []
        labels  = []
        #nirs=[]
        processed_ids =set() # keep track of ids
        
        for id_name in files_batch:
            #print(id_name)
            
                
                
            country = DataFeeder.getCountry(id_name.split('_')[2])
            # print(country)
            imagepath, imagename = DataFeeder.getRgbFile(self.imagepath, country, id_name)
            image = self.__load__(imagepath)
            #print(image.shape)
            # print(image.max(), image.min())
            images.append(image)
            
            #nirpath, nirname = DataFeeder.getNirFile(self.imagepath, country, id_name)
            #nir = self.__load__(nirpath)
            #print(nir.shape)
            #nirs.append(nir)
            
            covariatesrow = self.covariatesDf[self.covariatesDf['id']==id_name]
            covariatesrow = covariatesrow.head(1) 
            #labels.append(covariatesrow['frog_count'].values[0])
            #labels = np.array(labels).reshape(-1, 1)
            #print(labels)
            covariate = covariatesrow[["pdsi","pet","ppt","q","soil","tmax","tmin","vap","vpd","ws"]]
            covariate = np.array(covariate)
            # print(covariate.shape)
            covariate = self.normalizeData(covariate)
            covariates.append(covariate)
            
        

        images = np.array(images, dtype=np.float32)
        # print(images.shape)
        #labels = np.array(labels, dtype=np.float32)
        #labels_array = labels.reshape(-1, 1)
        #print(labels_array)
        
        #nirs = np.array(nirs, dtype=np.float32)
        covariates = np.array(covariates, dtype=np.float32)
        # print(covariates.shape)
        
        return [images,covariates]
    
    def normalizeData(self, data):
        return self.covscale.fit_transform(data.reshape(-1, 1))

    @staticmethod
    def getCountry(code):
        return 'test_data'

    @staticmethod
    def getRgbFile(path, country, id_name):
        filename = id_name.replace("cropped_images", "sentinel2_rgb")
        return os.path.join(path, country, id_name, filename+'.tif'), filename
    
    def getNirFile (path, country, id_name):
        filename = id_name.replace("cropped_images", "sentinel2_nir")
        return os.path.join(path, country, id_name, filename+'.tif'), filename
    
    def on_epoch_end(self):
        random.shuffle(self.ids)
    
    def __len__(self):
        return int(np.ceil(len(self.ids)/float(self.batch_size)))


def datafeeder(path, batch_size, image_size, skipdata='missing_test.csv'):
    csv_data = pd.read_csv(os.path.join(path, 'test_data_terraclimate_final.csv'))
    missing_data = pd.read_csv(skipdata)
    missing_data = list(missing_data['0'])
    image_id = list(csv_data['id'])
    image_id = [x for x in image_id if x not in missing_data]
    random.shuffle(image_id)

    test_feeder = DataFeeder(ids=image_id, path=path, batch_size=batch_size, image_size=image_size)

    return test_feeder




if __name__=='__main__':
    hyperparameters = {
        "dataset_path":'Sentinel_2',
        "train_split":1,
        "batch_size": 2,
        "input_shape": (3034, 2793, 3),
        "epochs": 10,
        "save_weight_epoch": 1
    }
    test_feeder = datafeeder(path=hyperparameters['dataset_path'], 
                                               
                                               batch_size=hyperparameters['batch_size'], 
                                               image_size=hyperparameters['input_shape'][0])


    [x1, x3] = test_feeder.__getitem__(0)
    print(x1.shape,x3.shape)
    # print(x2)
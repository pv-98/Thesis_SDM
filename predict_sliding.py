from datafeeder_test import DataFeeder
from fusionresnet_test import ResNetFusionModel
import tensorflow as tf
import pandas as pd
import os
import numpy as np
import cv2
from keras.models import load_model
os.environ["CUDA_VISIBLE_DEVICES"] = "7" 
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

def datafeeder(path, batch_size, image_size, skipdata='missing_test.csv'):
    csv_data = pd.read_csv(os.path.join(path, 'test_data_terraclimate_final.csv'))
    missing_data = pd.read_csv(skipdata)
    missing_data = list(missing_data['0'])
    image_id = list(csv_data['id'])
    image_id = [x for x in image_id if x not in missing_data]

    test_feeder = DataFeeder(ids=image_id, path=path, batch_size=batch_size, image_size=image_size)

    return test_feeder

def sliding_window_predict(model, image, numeric_data, window_size):
    height, width, _ = image.shape
    #predictions = []
    predictions_mini=0

    stride = window_size  # Set stride equal to window size to avoid overlapping

    for y in range(0, height - window_size + 1, stride):
        for x in range(0, width - window_size + 1, stride):
            window = image[y:y+window_size, x:x+window_size]
            window = np.expand_dims(window, axis=0)

            if y == 0 and x == 0:
                window_numeric = np.expand_dims(numeric_data, axis=0)
            prediction_mini = model([window, window_numeric])  
            print("Prediction shape:", prediction_mini.shape)
            print("prediction:", prediction_mini)
            #predictions_mini.append(prediction_mini)
            #print(predictions_mini)
            predictions_mini += prediction_mini
    #predictions = np.sum(predictions_mini.numpy(), axis=0)
            
            
            
    

    print(predictions_mini)

    return predictions_mini

def main():
    hyperparameters = {
        "input_shape": (512, 512, 3),
        "batch_size": 4,
        "dataset_path": 'Sentinel_2'
    }

    # Load the trained model
    model = ResNetFusionModel(input_shape=(512, 512, 3))

    
    
    # Create dummy input tensors
    dummy_image_input = tf.zeros((1,) + (512,512,3), dtype=tf.float32)
    dummy_numeric_input = tf.zeros((1, 10,1), dtype=tf.float32)  

    # Call the model with the dummy inputs to build the model
    _ = model([dummy_image_input, dummy_numeric_input])

    # Load the saved weights
    model.load_weights('Sentinel_2/test_weights_rgb/resnet_fusion_model_epoch151_acc10_1867.h5', skip_mismatch=True, by_name=True)
    # Load the test data using the data feeder
    test_data_path = 'Sentinel_2'  
    test_feeder = datafeeder(path=test_data_path, batch_size=hyperparameters['batch_size'], image_size=3034)

    # Make predictions on the test data
    predictions = []

    for i, (image_batch, numeric_batch) in enumerate(test_feeder):
        batch_size = hyperparameters['batch_size']
        #batch_predictions = np.zeros((batch_size, 3034, 3034))
        #batch_predictions

        for j in range(len(image_batch)):
            image = image_batch[j].astype(np.float32)
            #print(image.shape)
            numeric_data = numeric_batch[j].astype(np.float32)
            

            # Apply sliding window approach to get predictions for the current image
            window_size = 512  
            #stride = 256       
            prediction = sliding_window_predict(model, image,numeric_data, window_size)
            #batch_predictions=prediction
            #print(batch_predictions[j])

            predictions.extend(prediction.numpy())

    
    test_feeder_ids = [os.path.basename(path) for path in test_feeder.ids]
    
    # Ensure that the predictions list has the same length as test_feeder_ids
    predictions = predictions[:len(test_feeder_ids)]
    #print(len(predictions))
    #print(len(test_feeder_ids))
    
    
    predictions_df = pd.DataFrame({'id': test_feeder_ids, 'prediction': predictions})

    
    predictions_df.to_csv('predictions1_window.csv', index=False)

if __name__ == '__main__':
    main()

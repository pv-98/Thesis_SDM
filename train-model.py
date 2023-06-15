from data_feeder import DataFeederTest
#from datafeedCPP import DataFeederSAMP
from fusionResnet import ResNetFusionModel
import tensorflow as tf
import os
import csv
import numpy as np
from tqdm import tqdm

os.environ["CUDA_VISIBLE_DEVICES"] = "5" 
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

def datafeeder(main_folder, countries,hyperparameters, csv_file=None, train_split=0.8, is_train=True):
    # Create an instance of the data feeder
    train_data_feeder = DataFeederTest(main_folder,countries, batch_size=hyperparameters["batch_size"], csv_file=csv_file,  image_size=hyperparameters["input_shape"][0], train_split=train_split, is_train=True)
    test_data_feeder = DataFeederTest(main_folder,countries, batch_size=hyperparameters["batch_size"], csv_file=csv_file,  image_size=hyperparameters["input_shape"][0], train_split=train_split, is_train=False)
    return train_data_feeder, test_data_feeder

#def datafeederSAMP(hyperparameters):
    # Create an instance of the data feeder
    #train_data_feeder = DataFeederSAMP(input_shape=hyperparameters["input_shape"], batch_size=hyperparameters["batch_size"])
    #test_data_feeder = DataFeederSAMP(input_shape=hyperparameters["input_shape"], batch_size=hyperparameters["batch_size"])
    #return train_data_feeder, test_data_feeder


def train(hyperparameters,main_folder, countries, csv_file=None, train_split=0.8, is_train=True):
    train_data_feeder, test_data_feeder = datafeeder(main_folder, countries, hyperparameters, csv_file=csv_file, train_split=train_split, is_train=is_train)
    #train_data_feeder, test_data_feeder = datafeederSAMP(hyperparameters)
    #train_data_feeder

    # Create an instance of the Model
    model = ResNetFusionModel(input_shape=hyperparameters["input_shape"])

    # Optimizer
    optimizer = tf.keras.optimizers.Adam()

    # Loss function - MSE
    loss_fn = tf.keras.losses.MeanSquaredError()

    # Create metric objects for tracking the loss and accuracy
    train_loss = tf.keras.metrics.Mean()
    train_accuracy = tf.keras.metrics.BinaryAccuracy()
    train_mse = tf.keras.metrics.MeanSquaredError()
    train_mae = tf.keras.metrics.MeanAbsoluteError()

    test_loss = tf.keras.metrics.Mean()
    test_accuracy = tf.keras.metrics.BinaryAccuracy()
    test_mse = tf.keras.metrics.MeanSquaredError()
    test_mae = tf.keras.metrics.MeanAbsoluteError()

    # Create a directory for saving weights
    weights_dir = "weights"
    os.makedirs(weights_dir, exist_ok=True)

    # Create a CSV file to log metrics
    log_file = open("metrics.csv", "w", newline="")
    writer = csv.writer(log_file)
    writer.writerow(["Epoch", "Train Loss", "Train Accuracy", "Train MSE", "Train MAE", "Test Loss", "Test Accuracy", "Test MSE", "Test MAE"])


    epochs = hyperparameters["epochs"]
    # Training loop
    for epoch in range(epochs):
        print(f"Epoch {epoch + 1}/{epochs}")

        # Reset the metrics at the start of each epoch
        train_loss.reset_states()
        train_accuracy.reset_states()
        train_mse.reset_states()
        train_mae.reset_states()

        # Training
        for [image_batch, numeric_batch], labels_batch in tqdm(train_data_feeder, desc='Train'):
            image_batch = image_batch.astype(np.float32)
            numeric_batch = numeric_batch.astype(np.float32)
            #print(numeric_batch)
            # Open a GradientTape to record the operations
            with tf.GradientTape() as tape:
                # Forward pass
                logits = model([image_batch, numeric_batch])
                # Compute the loss value
                loss_value = loss_fn(labels_batch, logits)

            # Compute gradients
            gradients = tape.gradient(loss_value, model.trainable_variables)
            # Update weights using the optimizer
            optimizer.apply_gradients(zip(gradients, model.trainable_variables))

            # Update the training metrics
            train_loss(loss_value)
            train_accuracy(labels_batch, logits)
            train_mse(labels_batch, logits)
            train_mae(labels_batch, logits)

        # Testing
        for [image_batch, numeric_batch], labels_batch in tqdm(test_data_feeder, desc='Test'):
            image_batch = image_batch.astype(np.float32)
            numeric_batch = numeric_batch.astype(np.float32)
            # Forward pass
            test_logits = model([image_batch, numeric_batch])
            # Compute the loss value
            test_loss_value = loss_fn(labels_batch, test_logits)
            # Update the testing metrics
            test_loss(test_loss_value)
            test_accuracy(labels_batch, test_logits)
            test_mse(labels_batch, test_logits)
            test_mae(labels_batch, test_logits)

        # Save the model weights
        if epoch % hyperparameters["save_weight_epoch"] == 0:
            model_filename = f"resnet_fusion_model_epoch{epoch + 1}_acc{train_accuracy.result().numpy():.4f}.h5"
            model.save_weights(os.path.join(weights_dir, model_filename))

        # Log the metrics to CSV
        writer.writerow([epoch + 1, train_loss.result(), train_accuracy.result(), train_mse.result(), train_mae.result(),
                         test_loss.result(), test_accuracy.result(), test_mse.result(), test_mae.result()])

        # Print training and testing metrics for the epoch
        print(f"Epoch: {epoch}, Train Loss: {train_loss.result()}, Train Accuracy: {train_accuracy.result()}, Train MSE: {train_mse.result()}, Train MAE: {train_mae.result()}") 
        print(f"Epoch: {epoch}, Test  Loss: {test_loss.result()}, Test Accuracy: {test_accuracy.result()}, Test MSE:    {test_mse.result()}, Test MAE: {test_mae.result()}")


if __name__ == '__main__':
    # Set hyperparameters
    hyperparameters = {
        "input_shape": (256, 256, 3),
        "batch_size": 2,
        "epochs": 10,
        "save_weight_epoch": 1
    }
    
    #image_size = 256
    main_folder = "Sentinel_2"
    countries = ["australia", "costarica_new2", "southafrica"]
    #batch_size = 5
    csv_file = "Sentinel_2/preprocessed_with0_values.csv"
    train_split = 0.8
    is_train=True
    #input_shape = (256,256,3)

    train(hyperparameters,main_folder, countries, csv_file=csv_file, train_split=train_split, is_train=is_train)

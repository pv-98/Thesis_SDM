from data_feeder import DataFeederTest
#from datafeedCPP import DataFeederSAMP
from fusionResnet import ResNetFusionModel
import tensorflow as tf
import os
import csv
import numpy as np
from tqdm import tqdm
from tensorflow.keras.callbacks import ModelCheckpoint, TensorBoard

os.environ["CUDA_VISIBLE_DEVICES"] = "4" 
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

def datafeeder(main_folder, countries, hyperparameters, csv_file=None, train_split=0.8, is_train=True):
    train_data_feeder = DataFeederTest(main_folder, countries, batch_size=hyperparameters["batch_size"], csv_file=csv_file, image_size=hyperparameters["input_shape"][0], train_split=train_split, is_train=True)
    test_data_feeder = DataFeederTest(main_folder, countries, batch_size=hyperparameters["batch_size"], csv_file=csv_file, image_size=hyperparameters["input_shape"][0], train_split=train_split, is_train=False)
    return train_data_feeder, test_data_feeder


#def datafeederSAMP(hyperparameters):
    # Create an instance of the data feeder
    #train_data_feeder = DataFeederSAMP(input_shape=hyperparameters["input_shape"], batch_size=hyperparameters["batch_size"])
    #test_data_feeder = DataFeederSAMP(input_shape=hyperparameters["input_shape"], batch_size=hyperparameters["batch_size"])
    #return train_data_feeder, test_data_feeder

def train(hyperparameters, main_folder, countries, csv_file=None, train_split=0.8, is_train=True,resume_training=False):
    
    
        train_data_feeder, test_data_feeder = datafeeder(main_folder, countries, hyperparameters, csv_file=csv_file, train_split=train_split, is_train=is_train)
        #train_data_feeder, test_data_feeder = datafeederSAMP(hyperparameters)

        

        model = ResNetFusionModel(input_shape=hyperparameters["input_shape"])
        optimizer = tf.keras.optimizers.Adam(0.00001)
        loss_fn = tf.keras.losses.MeanSquaredError()

        train_loss = tf.keras.metrics.Mean()
        train_accuracy = tf.keras.metrics.BinaryAccuracy()
        train_mse = tf.keras.metrics.MeanSquaredError()
        train_mae = tf.keras.metrics.MeanAbsoluteError()

        test_loss = tf.keras.metrics.Mean()
        test_accuracy = tf.keras.metrics.BinaryAccuracy()
        test_mse = tf.keras.metrics.MeanSquaredError()
        test_mae = tf.keras.metrics.MeanAbsoluteError()

        weights_dir = "weights"
        os.makedirs(weights_dir, exist_ok=True)
        
        # Create a checkpoint manager to save checkpoints
        checkpoint_dir = "checkpoints1"
        os.makedirs(checkpoint_dir, exist_ok=True)
        checkpoint = tf.train.Checkpoint(optimizer=optimizer, model=model)
        checkpoint_manager = tf.train.CheckpointManager(checkpoint, checkpoint_dir, max_to_keep=hyperparameters["epochs"])

        log_file = open("metrics.csv", "w", newline="")
        writer = csv.writer(log_file)
        writer.writerow(["Epoch", "Train Loss", "Train Accuracy", "Train MSE", "Train MAE", "Test Loss", "Test Accuracy", "Test MSE", "Test MAE"])
        
        # Resume training if requested
        if resume_training:
            latest_checkpoint = checkpoint_manager.latest_checkpoint
            if latest_checkpoint:
                checkpoint.restore(latest_checkpoint)
                loaded_epoch = int(latest_checkpoint.split('-')[-1])
                start_epoch = loaded_epoch 
                print(f"Resumed training from checkpoint: {latest_checkpoint}")
            else:
                print("No checkpoints found. Starting training from scratch.")
                start_epoch = 1
        else:
            start_epoch = 1

        epochs = hyperparameters["epochs"]

        

        # Create a directory for TensorBoard logs
        log_dir = "logs"
        os.makedirs(log_dir, exist_ok=True)
        tensorboard_callback = TensorBoard(log_dir=log_dir)

        for epoch in range(start_epoch, epochs + 1):
            print(f"Epoch {epoch }/{epochs}")

            train_loss.reset_states()
            train_accuracy.reset_states()
            train_mse.reset_states()
            train_mae.reset_states()

            for [image_batch, numeric_batch], labels_batch in tqdm(train_data_feeder, desc='Train'):
                image_batch = image_batch.astype(np.float32)
                numeric_batch = numeric_batch.astype(np.float32)

                with tf.GradientTape() as tape:
                    logits = model([image_batch, numeric_batch])
                    loss_value = loss_fn(labels_batch, logits)

                gradients = tape.gradient(loss_value, model.trainable_variables)
                optimizer.apply_gradients(zip(gradients, model.trainable_variables))

                train_loss(loss_value)
                train_accuracy(labels_batch, logits)
                train_mse(labels_batch, logits)
                train_mae(labels_batch, logits)

            for [image_batch, numeric_batch], labels_batch in tqdm(test_data_feeder, desc='Test'):
                image_batch = image_batch.astype(np.float32)
                numeric_batch = numeric_batch.astype(np.float32)

                test_logits = model([image_batch, numeric_batch])
                test_loss_value = loss_fn(labels_batch, test_logits)
                test_loss(test_loss_value)
                test_accuracy(labels_batch, test_logits)
                test_mse(labels_batch, test_logits)
                test_mae(labels_batch, test_logits)

            if epoch % hyperparameters["save_weight_epoch"] == 0:
                checkpoint_manager.save()
                model_filename = f"resnet_fusion_model_epoch{epoch + 1}_acc{train_accuracy.result().numpy():.4f}.h5"
                model.save_weights(os.path.join(weights_dir, model_filename))

            writer.writerow([epoch + 1, train_loss.result(), train_accuracy.result(), train_mse.result(), train_mae.result(),test_loss.result(), test_accuracy.result(), test_mse.result(), test_mae.result()])

            print(f"Epoch: {epoch}, Train Loss: {train_loss.result()}, Train Accuracy: {train_accuracy.result()}, Train MSE: {train_mse.result()}, Train MAE: {train_mae.result()}") 
            print(f"Epoch: {epoch}, Test  Loss: {test_loss.result()}, Test Accuracy: {test_accuracy.result()}, Test MSE:    {test_mse.result()}, Test MAE: {test_mae.result()}")

            # Update TensorBoard logs
            with tf.summary.create_file_writer(log_dir).as_default():
                tf.summary.scalar('train_loss', train_loss.result(), step=epoch)
                tf.summary.scalar('train_accuracy', train_accuracy.result(), step=epoch)
                tf.summary.scalar('test_loss', test_loss.result(), step=epoch)
                tf.summary.scalar('test_accuracy', test_accuracy.result(), step=epoch)

            tensorboard_callback.on_epoch_end(epoch)
            

        log_file.close()

if __name__ == '__main__':
    hyperparameters = {
        "input_shape": (256, 256, 3),
        "batch_size": 2,
        "epochs": 100,
        "save_weight_epoch": 1
    }

    main_folder = "Sentinel_2"
    countries = ["australia", "costarica_new2", "southafrica"]
    csv_file = "Sentinel_2/preprocessed_with0_values.csv"
    train_split = 0.8
    is_train = True
    resume_training=False

    train(hyperparameters, main_folder, countries, csv_file=csv_file, train_split=train_split, is_train=is_train,resume_training=True)

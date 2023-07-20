import os
import re
import numpy as np
import rasterio

# Folder containing the subfolders with NIR and RGB images
base_folder = 'australia'

# Iterate over the subfolders in the base folder
for idx, folder_name in enumerate(os.listdir(base_folder)):
    print(idx)
    folder_path = os.path.join(base_folder, folder_name)

    # Check if the item in the base folder is a directory
    if os.path.isdir(folder_path):
        # Extract the relevant information from the subfolder name
        match = re.search(r'cropped_images_(.*)', folder_name)
        if match:
            subfolder_info = match.group(1)
        
        # Find the NIR and RGB image paths in the subfolder
        for file_name in os.listdir(folder_path):
            file_path = os.path.join(folder_path, file_name)
            
            if file_name.startswith('sentinel2_nir') and file_name.endswith('.tif'):
                nir_path = file_path
            elif file_name.startswith('sentinel2_rgb') and file_name.endswith('.tif'):
                rgb_path = file_path
        
        # Load the NIR and RGB images
        with rasterio.open(nir_path) as nir_src, rasterio.open(rgb_path) as rgb_src:
            nir = nir_src.read(1)
            rgb = np.transpose(rgb_src.read(), (1, 2, 0))
        
            # Perform NDVI calculation
            ndvi = (nir - rgb[:, :, 0]) / (nir + rgb[:, :, 0])
        
            # Save the NDVI image with the subfolder name
            ndvi_file_name = f'ndvi_{subfolder_info}.tif'
            ndvi_path = os.path.join(folder_path, ndvi_file_name)
            profile = nir_src.profile
            profile.update(dtype=rasterio.float32, count=1)
        
            with rasterio.open(ndvi_path, 'w', **profile) as ndvi_dst:
                ndvi_dst.write(ndvi.astype(rasterio.float32), 1)

import pandas as pd
import numpy as np
import radiomics
import matplotlib.pyplot as plt
import cv2
import SimpleITK as sitk
import torch
import radiomics
import os
from radiomics import featureextractor
#from radiomics.featureextractor import RadiomicsFeatureExtractor as featureextractor
from radiomics import imageoperations
import glob



params = {}

params['normalize'] = True
params['normalizeScale'] = 100  

params['binWidth'] = 5          

# Dimension settings
params['force2D'] = True        
params['force2Ddimension'] = 0  


params['imageType'] = {
    'Original': {},          # Features on the original image (must be included)
    'Wavelet': {},           # Wavelet decomposition filters (e.g., LHH, HLH, HHH)
    'LoG': {'sigma': [1.0, 2.0, 3.0]}, # Laplacian of Gaussian filters at different scales (sigma)
    'Square': {},            # I = I^2
    'SquareRoot': {},        # I = sqrt(I)
    'Logarithm': {},         # I = log(I)
    'Exponential': {}        # I = exp(I)
}

# Feature classes to enable
params['featureClass'] = {
    'shape2D': None,           
    'firstorder': None,        
    'glcm': None,              # Texture (Co-occurrence)
    'glrlm': None,             # Texture (Run Length)
    'glszm': None,             # Texture (Size Zone)
    'gldm': None,              # Texture (Dependence)
    'ngtdm': None              # Texture (Neighbor Tone)
}


# Function to extract radiomics features

def robust_radiomics_extractor(config_dict):
    extractor = featureextractor.RadiomicsFeatureExtractor(**config_dict)

    for feat in ['shape2D', 'firstorder', 'glcm', 'glrlm', 'glszm', 'gldm', 'ngtdm']:
        extractor.enableFeatureClassByName(feat)
    
    for img_type in config_dict.get('imageType', {}).keys():
        extractor.enableImageTypeByName(img_type)

    return extractor


def extract_radiomic_features(img, mask, params=params):
    extractor = robust_radiomics_extractor(params)

    try:
        result = extractor.execute(img, mask)
        clean_result = {k: v for k, v in result.items() if "diagnostic" not in k}
        return clean_result
    
    except Exception as e:
        print(f"Error: {e}")
        return None
    









'''
Created on Jul 10, 2025

@author: voodoocode
'''

import threadpoolctl
import mne
import os
import numpy as np
import finnpy.src_rec.sen_cov

VERBOSE_LVL = "Error"

#SUBJ_NAME = "Z446"
#SUBJ_NAME = "MNE"
#SUBJ_NAME = "TOR_ER"
#SUBJ_NAME = "Z446_ER"
SUBJ_NAME = "MNE_ER"

if (SUBJ_NAME == "Z446"):
    FIF_FILE = "/mnt/data/Professional/LMU/data/Finnpy20/raw_data/public_data/raw/sub-01_task-audiovisual_run-01_meg.fif"
elif(SUBJ_NAME == "MNE"):
    FIF_FILE = "/mnt/data/Professional/LMU/data/Finnpy20/raw_data/public_data/raw/sub-Z446_task-vowels_run-01_meg.fif"
elif(SUBJ_NAME == "TOR_ER"):
    SUBJ_NAME = "TOR_ER"
    FIF_FILE = "/mnt/data/Professional/UHN/projects/data/MEG-AD/empty_room_recording/rec.fif"
elif(SUBJ_NAME == "Z446_ER"):
    SUBJ_NAME = "SES19140615"
    FIF_FILE = "/mnt/data/Professional/LMU/data/Finnpy20/raw_data/public_data/raw/sub-emptyroom_ses-19140615_task-noise_meg.fif"
elif(SUBJ_NAME == "MNE_ER"):
    SUBJ_NAME = "SES19210819"
    FIF_FILE = "/mnt/data/Professional/LMU/data/Finnpy20/raw_data/public_data/raw/sub-emptyroom_ses-19210819_task-noise_meg.fif"

def eval_cov(accuracy):
    pre_data = mne.io.read_raw_fif(FIF_FILE, verbose = VERBOSE_LVL)
    sensor_data = pre_data.get_data(verbose = VERBOSE_LVL); fs = pre_data.info["sfreq"]
    ch_names = pre_data.ch_names
    ch_types = pre_data.get_channel_types()
    
    mag_chs = np.argwhere(np.asarray(ch_types) == "mag").squeeze(1); grad_chs = np.argwhere(np.asarray(ch_types) == "grad").squeeze(1)
    valid_chs = np.concatenate((mag_chs, grad_chs)); valid_chs = np.sort(valid_chs)
    sensor_data = sensor_data[valid_chs, :]; ch_names = (np.asarray(ch_names)[valid_chs]).tolist(); ch_types = (np.asarray(ch_types)[valid_chs]).tolist()
    
    sen_cov = finnpy.src_rec.sen_cov.run(sensor_data.T, fs, "MEG", np.ones(sensor_data.shape[0]),
                                         ch_names, ch_types, float_sz = accuracy,
                                         fast_eigendecomp_path = "/mnt/data/Professional/projects/finnpy/latest/finnpy_ext_eigen_decomp/Release_unix/libfinnpy_ext_eigen_decomp.so")
    return sen_cov.evecs

def calc_err1(mat1, mat2):
    return float(np.percentile(mat1 - mat2, 90)/(np.max([np.sqrt(np.var(mat1)), np.sqrt(np.var(mat2))])))
    #return np.sum((mat1 - mat2)/mat1)/mat1.size

def calc_err2(mat1, mat2):
    return 0
    #return np.sum((2 * np.abs(mat1 - mat2))/(np.abs(mat1) + np.abs(mat2)))/mat1.size

def calc_err3(mat1, mat2):
    return 0
    #return np.sum(np.arctan(np.abs(mat1 - mat2)/((np.abs(mat1) + np.abs(mat2))/2)))/mat1.size/((np.pi)/2)

def compute_error(cov_32, cov_64, cov_128, cov_256):
    ref_val = cov_256
    names = ["cov_32", "cov_64", "cov_128"]
    
    errs = list()
    for cov in [cov_32, cov_64, cov_128]:
        err1 = calc_err1(np.abs(cov), np.abs(ref_val))
        err2 = calc_err2(np.abs(cov), np.abs(ref_val))
        err3 = calc_err3(np.abs(cov), np.abs(ref_val))
        errs.append([err1, err2, err3])
    
    for (err_idx, err) in enumerate(errs):
        print(names[err_idx], err)

def main():
    cov_32 = eval_cov(32); print("A")
    np.save(SUBJ_NAME+"cov_32.npy", cov_32)
    cov_64 = eval_cov(64); print("B")
    np.save(SUBJ_NAME+"cov_64.npy", cov_64)
    cov_128 = eval_cov(128); print("C")
    np.save(SUBJ_NAME+"cov_128.npy", cov_128)
    cov_256 = eval_cov(256); print("D")
    np.save(SUBJ_NAME+"cov_256.npy", cov_256)
        
    #===========================================================================
    # if (os.path.exists(SUBJ_NAME+"cov_32.npy")):
    #     cov_32 = np.load(SUBJ_NAME+"cov_32.npy")
    # else:
    #     cov_32 = eval_cov(32)
    #     np.save(SUBJ_NAME+"cov_32.npy", cov_32)
    # if (os.path.exists(SUBJ_NAME+"cov_64.npy")):
    #     cov_64 = np.load(SUBJ_NAME+"cov_64.npy")
    # else:
    #     cov_64 = eval_cov(64)
    #     np.save(SUBJ_NAME+"cov_64.npy", cov_64)
    # if (os.path.exists(SUBJ_NAME+"cov_128.npy")):
    #     cov_128 = np.load(SUBJ_NAME+"cov_128.npy")
    # else:
    #     cov_128 = eval_cov(128)
    #     np.save(SUBJ_NAME+"cov_128.npy", cov_128)
    # if (os.path.exists(SUBJ_NAME+"cov_256.npy")):
    #     cov_256 = np.load(SUBJ_NAME+"cov_256.npy")
    # else:
    #     cov_256 = eval_cov(256)
    #     np.save(SUBJ_NAME+"cov_256.npy", cov_256)
    #===========================================================================

    compute_error(cov_32, cov_64, cov_128, cov_256)
    
    
main()

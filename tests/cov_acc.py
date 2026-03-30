'''
Created on Jul 10, 2025

@author: voodoocode
'''

import sys
import threadpoolctl
import mne
import os
import numpy as np
import finnpy.src_rec.sen_cov

VERBOSE_LVL = "Error"

if (len(sys.argv) != 2):
    raise AssertionError("Subject name missing, can be 'TOR_ER', 'Z446_ER', or 'MNE_ER'")

SUBJ_NAME = sys.argv[1]

#SUBJ_NAME = "TOR_ER"
#SUBJ_NAME = "Z446_ER"
#SUBJ_NAME = "MNE_ER"

#===============================================================================
# if(SUBJ_NAME == "TOR_ER"):
#     SUBJ_NAME = "TOR_ER"
#     FIF_FILE = "/mnt/data/Professional/UHN/projects/data/MEG-AD/empty_room_recording/rec.fif"
# elif(SUBJ_NAME == "Z446_ER"):
#     SUBJ_NAME = "SES19140615"
#     FIF_FILE = "/mnt/data/Professional/LMU/data/Finnpy20/raw_data/public_data/raw/sub-emptyroom_ses-19140615_task-noise_meg.fif"
# elif(SUBJ_NAME == "MNE_ER"):
#     SUBJ_NAME = "SES19210819"
#     FIF_FILE = "/mnt/data/Professional/LMU/data/Finnpy20/raw_data/public_data/raw/sub-emptyroom_ses-19210819_task-noise_meg.fif"
#===============================================================================

if(SUBJ_NAME == "TOR_ER"):
    SUBJ_NAME = "TOR_ER"
    FIF_FILE = "/workspace/tests/data/benchmark/meg/TOR_ER.fif"
elif(SUBJ_NAME == "Z446_ER"):
    SUBJ_NAME = "SES19140615"
    FIF_FILE = "/workspace/tests/data/benchmark/meg/Z446_ER.fif"
elif(SUBJ_NAME == "MNE_ER"):
    SUBJ_NAME = "SES19210819"
    FIF_FILE = "/workspace/tests/data/benchmark/meg/MNE_ER.fif"
LIB_PATH = "/workspace/tests/data/benchmark/finnpy/extensions/ex_eigen_decomp/build/libex_eigen_decomp_release.so"

def eval_cov(accuracy):
    pre_data = mne.io.read_raw_fif(FIF_FILE, verbose = VERBOSE_LVL)
    sensor_data = pre_data.get_data(verbose = VERBOSE_LVL); fs = pre_data.info["sfreq"]
    ch_names = pre_data.ch_names
    ch_types = pre_data.get_channel_types()
    
    mag_chs = np.argwhere(np.asarray(ch_types) == "mag").squeeze(1); grad_chs = np.argwhere(np.asarray(ch_types) == "grad").squeeze(1)
    valid_chs = np.concatenate((mag_chs, grad_chs)); valid_chs = np.sort(valid_chs)
    sensor_data = sensor_data[valid_chs, :]; ch_names = (np.asarray(ch_names)[valid_chs]).tolist(); ch_types = (np.asarray(ch_types)[valid_chs]).tolist()
    
    sen_cov = finnpy.src_rec.sen_cov.run(sensor_data.T, fs, "MEG", 
                                         ch_names, ch_types, float_sz = accuracy,
                                         fast_eigendecomp_path = LIB_PATH)
    return sen_cov.evecs

def calc_err1(mat1, mat2):
    return float(np.percentile(mat1 - mat2, 90)/(np.max([np.sqrt(np.var(mat1)), np.sqrt(np.var(mat2))])))

def compute_error(cov_32, cov_64, cov_128, cov_256):
    ref_val = cov_256
    names = ["cov_32", "cov_64", "cov_128"]
    
    errs = list()
    for cov in [cov_32, cov_64, cov_128]:
        err1 = calc_err1(np.abs(cov), np.abs(ref_val))
        errs.append(err1)
    for (err_idx, err) in enumerate(errs):
        print(names[err_idx], err)

def main():
    print("Getting 32-bit")
    if (os.path.exists(SUBJ_NAME+"cov_32.npy")):
        cov_32 = np.load(SUBJ_NAME+"cov_32.npy")
    else:
        cov_32 = eval_cov(32)
        np.save(SUBJ_NAME+"cov_32.npy", cov_32)
        
    print("Getting 64-bit")
    if (os.path.exists(SUBJ_NAME+"cov_64.npy")):
        cov_64 = np.load(SUBJ_NAME+"cov_64.npy")
    else:
        cov_64 = eval_cov(64)
        np.save(SUBJ_NAME+"cov_64.npy", cov_64)
        
    print("Getting 128-bit")
    if (os.path.exists(SUBJ_NAME+"cov_128.npy")):
        cov_128 = np.load(SUBJ_NAME+"cov_128.npy")
    else:
        cov_128 = eval_cov(128)
        np.save(SUBJ_NAME+"cov_128.npy", cov_128)
        
    print("Getting 256-bit")
    if (os.path.exists(SUBJ_NAME+"cov_256.npy")):
        cov_256 = np.load(SUBJ_NAME+"cov_256.npy")
    else:
        cov_256 = eval_cov(256)
        np.save(SUBJ_NAME+"cov_256.npy", cov_256)

    compute_error(cov_32, cov_64, cov_128, cov_256)
    
    
main()

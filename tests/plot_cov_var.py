'''
Created on Mar 18, 2026

@author: voodoocode
'''

import os
import shutil

import numpy as np
import mne.io

import finnpy.src_rec.extract_anatomy
import finnpy.src_rec.sen_cov
import finnpy.src_rec.coreg
import finnpy.src_rec.bem_mdl
import finnpy.src_rec.cort_mdl
import finnpy.src_rec.fwd_mdl
import finnpy.src_rec.inv_mdl
import finnpy.visualization.plot_src_rec as psr


#COV_PATH = "/mnt/data/Professional/LMU/code/source_reconstruction_21/tests/TOR_ERcov_"
COV_PATH = "/mnt/data/Professional/LMU/code/source_reconstruction_21/tests/SES19210819cov_"
TEST_COVS = ["32", "64", None]
REF_COV = "128"

REC_DEMO = "/mnt/data/Professional/LMU/data/Finnpy20/raw_data/public_data/raw/sub-Z446_task-vowels_run-01_meg.fif"
REC_COV = "/mnt/data/Professional/LMU/data/Finnpy20/raw_data/public_data/raw/sub-emptyroom_ses-19210819_task-noise_meg.fif"

FS_PATH = "/usr/local/freesurfer/7.4.1/"
ANATOMY_PATH = "/mnt/data/Professional/LMU/data/Finnpy20/raw_data/public_data/anatomy"
FS_LICENSE = "/usr/local/freesurfer/7.4.1/license.txt"
SUBJ_NAME = "MNE"

def prep_files():
    anatomy_path = ANATOMY_PATH + "/cov_test"
        
    if (os.path.exists(anatomy_path)):
        shutil.rmtree(anatomy_path)
    
    shutil.copytree(ANATOMY_PATH + "/" + SUBJ_NAME, anatomy_path + "/" + SUBJ_NAME)
    
    return anatomy_path

def calc_cov_diff(test_idx):
    ref_cov = np.load(COV_PATH + REF_COV + ".npy")
    test_cov = np.load(COV_PATH + TEST_COVS[test_idx] + ".npy")
    
    return (ref_cov - test_cov, test_cov)

def load_fif_data(path):
    meta_data = mne.io.read_raw_fif(path, verbose = "ERROR")
    data = meta_data.get_data(); fs = meta_data.info["sfreq"]
    ch_names = meta_data.ch_names
    ch_types = meta_data.get_channel_types()
    mag_chs = np.argwhere(np.asarray(ch_types) == "mag").squeeze(1); grad_chs = np.argwhere(np.asarray(ch_types) == "grad").squeeze(1)
    valid_chs = np.concatenate((mag_chs, grad_chs)); valid_chs = np.sort(valid_chs)
    data = data[valid_chs, :]; ch_names = (np.asarray(ch_names)[valid_chs]).tolist(); ch_types = (np.asarray(ch_types)[valid_chs]).tolist()
    
    return (data, fs, ch_names, ch_types)

def main():
    plots = list()
    for test_idx in range(3):
        anatomy_path = prep_files()
        finnpy.src_rec.extract_anatomy.init_paths(FS_PATH, anatomy_path, None, None, FS_LICENSE)
        
        (coreg, _) = finnpy.src_rec.coreg.run(SUBJ_NAME, anatomy_path, "MEG", rec_info = REC_DEMO); print("coreg")
        
        #finnpy.src_rec.coreg.plot_coregistration(coreg, "MEG", anatomy_path, SUBJ_NAME, rec_info = REC_DEMO)
        
        bem_mdl = finnpy.src_rec.bem_mdl.run(FS_PATH, anatomy_path, SUBJ_NAME, "MEG", coreg); print("bem")
        cort_mdl = finnpy.src_rec.cort_mdl.get(anatomy_path, SUBJ_NAME, "MEG", coreg, bem_mdl); print("cort")
        if (os.path.exists("test_cov_rest_fwd_sol.npy") is False):
            fwd_sol = finnpy.src_rec.fwd_mdl.compute(bem_mdl, cort_mdl, coreg, "MEG", REC_DEMO); print("fwd")
            rest_fwd_sol = finnpy.src_rec.fwd_mdl.restrict(cort_mdl, fwd_sol, coreg); print("rest")
            np.save("test_cov_rest_fwd_sol.npy", rest_fwd_sol)
        else:
            rest_fwd_sol = np.load("test_cov_rest_fwd_sol.npy")
            print("jmp rest")
        
        (er_data, er_fs, er_ch_names, er_ch_types) = load_fif_data(REC_COV)
        er_ch_names = [ch_name.replace(" ","") for ch_name in er_ch_names]
        sen_cov = finnpy.src_rec.sen_cov.run(er_data.T, er_fs, "MEG", er_ch_names, np.asarray(er_ch_types),
                                             fast_eigendecomp_path = "/mnt/data/Professional/projects/finnpy/extensions/ex_eigen_decomp/build/libex_eigen_decomp_release.so",
                                             float_sz = 64); print("sen_cov")
        if (TEST_COVS[test_idx] is not None):
            print("sen_cov mod %s" % (TEST_COVS[test_idx],))
            (sen_cov_diff, test_cov) = calc_cov_diff(test_idx)
            norm_sen_cov_diff = sen_cov_diff / ((np.percentile(sen_cov.evecs, 90) - np.percentile(sen_cov.evecs, 10)) / (np.percentile(test_cov, 90) - np.percentile(test_cov, 10))) 
            sen_cov.evecs = sen_cov.evecs + norm_sen_cov_diff
            
        inv = finnpy.src_rec.inv_mdl.compute(sen_cov, rest_fwd_sol, "MEG", REC_DEMO); print("inv")
         
        (subj_data, subj_fs, subj_ch_names, _) = load_fif_data(REC_DEMO)
        subj_data = subj_data[:, :int(subj_fs * 10)]
        subj_data[subj_ch_names.index("MEG2221"), :] += 10000 
        src_data = finnpy.src_rec.inv_mdl.apply(subj_data, inv)
        
        print("Plotting")
        color_data = np.mean(np.abs(src_data), axis = 1)
        psr.plot_subj_space(cort_mdl, color_data, "MEG", REC_DEMO, coreg, title = str(test_idx), show = True)
        
        shutil.rmtree(anatomy_path)
    
main()
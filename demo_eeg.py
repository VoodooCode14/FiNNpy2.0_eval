'''
Created on Mar 18, 2025

@author: voodoocode
'''

import finnpy.file_io.load_brainvision_data as lbvd
import finnpy.src_rec.sen_cov
import threadpoolctl
import numpy as np
import os
import finnpy.src_rec.subj_to_fsavg
#import finnpy.src_rec.extract_anatomy
import finnpy.src_rec.coreg
import finnpy.src_rec.bem_mdl
import finnpy.src_rec.cort_mdl
import finnpy.src_rec.fwd_mdl
import finnpy.src_rec.inv_mdl
import finnpy.src_rec.avg_src_reg
import finnpy.file_io.data_manager as dm
import finnpy.basic.downsampling as ds
import finnpy.filters.frequency as ff
import finnpy.basic.car as car
import finnpy.visualization.plot_src_rec as psr

DATA_PATH = "/mnt/data/Professional/LMU/data/Finnpy20/raw_data/eeg_data/left04.vhdr"
MISC_PATH = "/mnt/data/Professional/LMU/data/Finnpy20/misc/"
COV_PATH = "/mnt/data/Professional/LMU/data/Finnpy20/raw_data/eeg_cov/"
CH_NAMES = [str(idx) for idx in range(64)]

FS_PATH = "/usr/local/freesurfer/7.4.1/"
ANATOMY_PATH = "/mnt/data/Professional/LMU/data/Finnpy20/raw_data/anatomy/"
SUBJ_NAME = "demo_pat"
T1_PATH = "/mnt/data/Professional/LMU/data/Finnpy20/raw_data/scans/T1.mgz"

TGT_FS = 300

def get_data():
    data = lbvd.run(DATA_PATH, verbose = "error")
    fs = data.info["sfreq"]
    raw_data = data.get_data()
    raw_data = raw_data[:64, :]
    ch_names = data.ch_names[:64]
    
    return (raw_data, fs, ch_names)

def main():
    threadpoolctl.threadpool_limits(1, user_api='blas')
    overwrite_fs_extract = False
    overwrite_ws_extract = False
    
    import shutil
    if (os.path.exists("/mnt/data/Professional/LMU/code/source_reconstruction_21/eeg_sen_cov")):
        shutil.rmtree("/mnt/data/Professional/LMU/code/source_reconstruction_21/eeg_sen_cov")
    if (os.path.exists("/mnt/data/Professional/LMU/code/source_reconstruction_21/eeg_inv_mdl")):
        shutil.rmtree("/mnt/data/Professional/LMU/code/source_reconstruction_21/eeg_inv_mdl")
    if (os.path.exists("/mnt/data/Professional/LMU/data/Finnpy20/raw_data/eeg_cov")):
        shutil.rmtree("/mnt/data/Professional/LMU/data/Finnpy20/raw_data/eeg_cov")
    
    duration_s = 10
    (sensor_data, fs, ch_names) = get_data()
    sensor_data = sensor_data[:, :int(fs * duration_s)]
    
    #########################################
    # Need to make an evaluation            #
    # 1) Unity matrix                       #
    # 2) Filter out frequencies of interest #
    # 3) Central elements only              #
    #########################################
    
    if (os.path.exists("tmp_files/old/eeg_sen_cov") == False):
        sen_cov = finnpy.src_rec.sen_cov.run(sensor_data.T, fs, COV_PATH, "EEG", np.ones(sensor_data.shape[0]), ch_names, ["eeg"] * 64,
                                             fast_eigendecomp_path = "/mnt/data/Professional/projects/finnpy/latest/finnpy_ext_eigen_decomp/Debug/libfinnpy_ext_eigen_decomp.so",
                                             float_sz = 256, overwrite = True)
        dm.save(sen_cov, "tmp_files/old/eeg_sen_cov")
    else:
        sen_cov = dm.load("tmp_files/old/eeg_sen_cov")
    
    sensor_data = car.run(sensor_data)
    ds_sensor_data = list()
    for ch_idx in range(sensor_data.shape[0]):
        loc_data = ff.fir(sensor_data[ch_idx, :], None, 149, 1, fs)
        loc_data = ds.run(loc_data, fs, TGT_FS)
        ds_sensor_data.append(loc_data)
    fs = TGT_FS
    ds_sensor_data = np.asarray(ds_sensor_data)
    ds_sensor_data[ch_names.index("C4"), :] += 10000
    
    #===========================================================================
    # sen_cov = dm.load("/mnt/data/Professional/LMU/code/source_reconstruction_21/old/sen_cov")
    # finnpy.src_rec.extract_anatomy.init_paths(FS_PATH, ANATOMY_PATH)
    # finnpy.src_rec.extract_anatomy.extract_mri_anatomy(ANATOMY_PATH, SUBJ_NAME, T1_PATH, overwrite = overwrite_fs_extract)
    # finnpy.src_rec.extract_anatomy.extract_skull_skin(ANATOMY_PATH, SUBJ_NAME, preflood_height = 25, overwrite = overwrite_ws_extract)
    # finnpy.src_rec.extract_anatomy.calc_head_model(ANATOMY_PATH, SUBJ_NAME)
    # finnpy.src_rec.subj_to_fsavg.prepare(FS_PATH, ANATOMY_PATH, SUBJ_NAME) # Not needed here as demo uses FS average already
    #===========================================================================
    
    if (os.path.exists("tmp_files/old/eeg_coreg") == False):
        (coreg, _) = finnpy.src_rec.coreg.run(SUBJ_NAME, ANATOMY_PATH, "EEG", rec_info = "1020") # Should be correct, need to re-check weights as 50/200 seem high
        dm.save(coreg, "tmp_files/old/eeg_coreg")
    else:
        coreg = dm.load("tmp_files/old/eeg_coreg")
    #finnpy.src_rec.coreg.plot_coregistration(coreg, "EEG", ANATOMY_PATH, SUBJ_NAME)    
    
    if (os.path.exists("tmp_files/old/eeg_bem_mdl") == False):
        bem_mdl = finnpy.src_rec.bem_mdl.run(FS_PATH, ANATOMY_PATH, SUBJ_NAME, "EEG", coreg)
        dm.save(bem_mdl, "tmp_files/old/eeg_bem_mdl")
    else:
        bem_mdl = dm.load("tmp_files/old/eeg_bem_mdl")
        
    if (os.path.exists("tmp_files/old/eeg_cort_mdl") == False):
        cort_mdl = finnpy.src_rec.cort_mdl.get(ANATOMY_PATH, SUBJ_NAME, "EEG", coreg, bem_mdl)
        dm.save(cort_mdl, "tmp_files/old/eeg_cort_mdl")
    else:
        cort_mdl = dm.load("tmp_files/old/eeg_cort_mdl")
    
    if (os.path.exists("tmp_files/old/eeg_fwd_sol") == False):
        fwd_sol = finnpy.src_rec.fwd_mdl.compute(bem_mdl, cort_mdl, coreg, "EEG", ["1020", ch_names])
        dm.save(fwd_sol, "tmp_files/old/eeg_fwd_sol")
    else:
        fwd_sol = dm.load("tmp_files/old/eeg_fwd_sol")
    if (os.path.exists("tmp_files/old/eeg_rest_fwd_sol") == False):
        rest_fwd_sol = finnpy.src_rec.fwd_mdl.restrict(cort_mdl, fwd_sol, coreg)
        dm.save(rest_fwd_sol, "tmp_files/old/eeg_rest_fwd_sol")
    else:
        rest_fwd_sol = dm.load("tmp_files/old/eeg_rest_fwd_sol")
    if (os.path.exists("tmp_files/old/eeg_inv_mdl") == False):
        inv_mdl = finnpy.src_rec.inv_mdl.compute(sen_cov, rest_fwd_sol, "EEG", ["1020", ch_names])
        dm.save(inv_mdl, "tmp_files/old/eeg_inv_mdl")
    else:
        inv_mdl = dm.load("tmp_files/old/eeg_inv_mdl")
    
    if (os.path.exists("tmp_files/old/eeg_subj_to_fsavg_mdl") == False):
        subj_to_fsavg_mdl = finnpy.src_rec.subj_to_fsavg.compute(cort_mdl, ANATOMY_PATH, SUBJ_NAME, FS_PATH, False)
        dm.save(subj_to_fsavg_mdl, "tmp_files/old/eeg_subj_to_fsavg_mdl")
    else:
        subj_to_fsavg_mdl = dm.load("tmp_files/old/eeg_subj_to_fsavg_mdl")
    
    src_data = finnpy.src_rec.inv_mdl.apply(ds_sensor_data, inv_mdl)
    
    #===========================================================================
    # print("Plot 1")
    # color_data = np.mean(np.abs(src_data), axis = 1)
    # psr.plot_subj_space(cort_mdl, color_data, "EEG", ["1020", ch_names], coreg, ch_names)
    #===========================================================================
     
    print("Plot 2")
    src_fsavg_data = finnpy.src_rec.subj_to_fsavg.apply(subj_to_fsavg_mdl, src_data)
    color_data = np.mean(np.abs(src_fsavg_data), axis = 1)
    psr.plot_fsavg_space(subj_to_fsavg_mdl, color_data, "EEG", ["1020", ch_names], coreg, ch_names)
    
    print("Plot 3")
    src_fsavg_data = finnpy.src_rec.subj_to_fsavg.apply(subj_to_fsavg_mdl, src_data)
    (src_avg_data, morphed_channels, region_names) = finnpy.src_rec.avg_src_reg.run(src_fsavg_data, subj_to_fsavg_mdl, FS_PATH)
    color_data = np.mean(np.abs(src_avg_data), axis = 1)
    psr.plot_reg_avg(subj_to_fsavg_mdl, morphed_channels, color_data, "EEG", ["1020", ch_names], coreg, ch_names)
    
    import matplotlib.pyplot as plt
    plt.bar(region_names, np.sum(np.abs(src_avg_data), axis = 1))
    plt.xticks(rotation=25)
    plt.show()
    
    print("Completed")
    
    #===========================================================================
    # src_data = list()
    # for (epoch_idx, sen_data_epoch) in enumerate(sen_data):
    #     src_data_epoch = finnpy.src_rec.inv_mdl.apply(sen_data_epoch, inv_mdl)
    #     src_data.append(src_data_epoch)
    # src_data = np.asarray(src_data)
    #===========================================================================
    
    
#===============================================================================
# import sys
# sys.path.append('/mnt/data/Programs/pyvmmonitor/public_api')
# import pyvmmonitor
# pyvmmonitor.connect()
#===============================================================================
    
main()












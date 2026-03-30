'''
Created on Jul 10, 2025

@author: voodoocode
'''

import threadpoolctl
import numpy as np
import mne.io
import multiprocessing
import tests.tools
import time
import os
import sys

import finnpy.src_rec.sen_cov
import finnpy.src_rec.extract_anatomy
import finnpy.src_rec.coreg
import finnpy.src_rec.bem_mdl
import finnpy.src_rec.cort_mdl
import finnpy.src_rec.fwd_mdl
import finnpy.src_rec.inv_mdl
import shutil
import datetime

if (len(sys.argv) != 4):
    raise AssertionError("Subject name required, can be 'MNE' or 'Z446'. Mode required, can be 'finnpy' or 'mne'. Max process count required, must be int.")

SUBJ_NAME = sys.argv[1]
MODE = sys.argv[2]
CPU_CNT = int(sys.argv[3])

FS_PATH = "/workspace/tests/data/freesurfer/7.4.1/"
ANATOMY_PATH = "/workspace/tests/data/benchmark/anatomy"
FS_LICENSE = "/usr/local/freesurfer/7.4.1/license.txt"

#===============================================================================
# SUBJ_NAME = "Z446"
# SUBJ_NAME = "MNE"
# MODE = "finnpy"
# MODE = "mne"
#===============================================================================

#===============================================================================
# if (SUBJ_NAME == "MNE"):
#     FIF_FILE = "/mnt/data/Professional/LMU/data/Finnpy20/raw_data/public_data/raw/sub-01_task-audiovisual_run-01_meg.fif"
#     T1_PATH = "/mnt/data/Professional/LMU/data/Finnpy20/raw_data/public_data/T1/sub-01_T1w.nii"
# elif(SUBJ_NAME == "Z446"):
#     FIF_FILE = "/mnt/data/Professional/LMU/data/Finnpy20/raw_data/public_data/raw/sub-Z446_task-vowels_run-01_meg.fif"
#     T1_PATH = "/mnt/data/Professional/LMU/data/Finnpy20/raw_data/public_data/T1/sub-Z446_T1w.nii"
#===============================================================================
    
if (SUBJ_NAME == "MNE"):
    FIF_FILE = "/workspace/tests/data/benchmark/meg/MNE_Data.fif"
    T1_PATH = "/workspace/tests/data/benchmark/anatomy/raw/MNE_T1w.nii"
elif(SUBJ_NAME == "Z446"):
    FIF_FILE = "/workspace/tests/data/benchmark/meg/Z446_Data.fif"
    T1_PATH = "/workspace/tests/data/benchmark/anatomy/raw/Z446_T1w.nii"
    
VERBOSE_LVL = "Error"
LIB_PATH = "/workspace/tests/data/benchmark/finnpy/extensions/ex_eigen_decomp/build/libex_eigen_decomp_release.so"

def prep():
    finnpy.src_rec.extract_anatomy.init_paths(FS_PATH, ANATOMY_PATH)
    finnpy.src_rec.extract_anatomy.extract_mri(ANATOMY_PATH, SUBJ_NAME, T1_PATH, overwrite = True)
    finnpy.src_rec.extract_anatomy.get_head_model(ANATOMY_PATH, SUBJ_NAME)
    finnpy.src_rec.extract_anatomy.get_skull_skin(ANATOMY_PATH, SUBJ_NAME, preflood_height = 25, overwrite = True)
    
def recon_finnpy(subj_name, anatomy_path, state_flag):
    state_flag.value = 0
    threadpoolctl.threadpool_limits(1, user_api='blas')
    
    finnpy.src_rec.extract_anatomy.init_paths(FS_PATH, anatomy_path, None, None, FS_LICENSE)
    
    pre_data = mne.io.read_raw_fif(FIF_FILE, verbose = "ERROR")
    sensor_data = pre_data.get_data(); fs = pre_data.info["sfreq"]
    ch_names = pre_data.ch_names
    ch_types = pre_data.get_channel_types()
    mag_chs = np.argwhere(np.asarray(ch_types) == "mag").squeeze(1); grad_chs = np.argwhere(np.asarray(ch_types) == "grad").squeeze(1)
    valid_chs = np.concatenate((mag_chs, grad_chs)); valid_chs = np.sort(valid_chs)
    sensor_data = sensor_data[valid_chs, :]; ch_names = (np.asarray(ch_names)[valid_chs]).tolist(); ch_types = (np.asarray(ch_types)[valid_chs]).tolist()
    sensor_data = sensor_data.T
    print("data"); state_flag.value = 1
    
    time.sleep(15)
    print("start"); state_flag.value = 2
    
    sen_cov = finnpy.src_rec.sen_cov.run(sensor_data, fs, "MEG", ch_names, np.asarray(ch_types),
                                         fast_eigendecomp_path = LIB_PATH,
                                         float_sz = 64)
    print("sen_cov")

    (coreg, _) = finnpy.src_rec.coreg.run(subj_name, anatomy_path, "MEG", rec_info = FIF_FILE); print("coreg")
    bem_mdl = finnpy.src_rec.bem_mdl.run(FS_PATH, anatomy_path, subj_name, "MEG", coreg); print("bem")
    cort_mdl = finnpy.src_rec.cort_mdl.get(anatomy_path, subj_name, "MEG", coreg, bem_mdl); print("cort")
    fwd_sol = finnpy.src_rec.fwd_mdl.compute(bem_mdl, cort_mdl, coreg, "MEG", FIF_FILE); print("fwd")
    rest_fwd_sol = finnpy.src_rec.fwd_mdl.restrict(cort_mdl, fwd_sol, coreg); print("rest")
    inv = finnpy.src_rec.inv_mdl.compute(sen_cov, rest_fwd_sol, "MEG", FIF_FILE);
    print("inv"); state_flag.value = 3

def recon_mne(subj_name, anatomy_path, state_flag):
    state_flag.value = 0
    threadpoolctl.threadpool_limits(1, user_api='blas')
    
    os.environ["FREESURFER_HOME"]   = FS_PATH
    os.environ["FSFAST_HOME"]       = FS_PATH + "fsfast/"
    os.environ["FSF_OUTPUT_FORMAT"] = "nii.gz"
    os.environ["SUBJECTS_DIR"]      = anatomy_path
    os.environ["MNI_DIR"]           = FS_PATH + "mni/"
    
    os.environ["PATH"] = os.environ["PATH"]+":"+os.environ['FREESURFER_HOME']+"bin/"
    os.environ["PATH"] = os.environ["PATH"]+":"+os.environ['FSFAST_HOME']+"bin/"
    
    mne.set_config("FREESURFER_HOME", FS_PATH)
    raw = mne.io.read_raw_fif(FIF_FILE, preload = True, verbose = "ERROR")
    print("data"); state_flag.value = 1
    
    time.sleep(15)
    print("start"); state_flag.value = 2
    
    sensor_noise_cov = mne.compute_raw_covariance(raw, reject = dict(grad=4000e-12, mag=4e-11), method = "empirical", verbose = "ERROR", n_jobs = 1)
    print("sen_cov")
    
    src_space = mne.setup_source_space(subject = subj_name, spacing = "oct6", surface = "white", subjects_dir = anatomy_path,
                                       add_dist = True, n_jobs = 1, verbose = VERBOSE_LVL)
    
    # Needs to be deactivated to prevent an unnecessary external FS call.
    #===========================================================================
    # mne.bem.make_watershed_bem(subject = subj_name, subjects_dir = anatomy_path, overwrite = False, volume = "T1",
    #                            atlas = False, gcaatlas = False, preflood = 25, show = False,
    #                            copy = False, T1 = None, brainmask = "ws.mgz", verbose = VERBOSE_LVL)
    #===========================================================================
    conductivity = (0.3,)
    # print("watershed")
    
    bem_model = mne.make_bem_model(subject = subj_name, ico = 4, conductivity = conductivity, subjects_dir = anatomy_path, verbose = VERBOSE_LVL)
    bem_solution = mne.make_bem_solution(bem_model, verbose = VERBOSE_LVL)
        
    info = mne.io.read_info(FIF_FILE, verbose = VERBOSE_LVL)
    mne.bem.make_scalp_surfaces(subject = subj_name, subjects_dir = anatomy_path, force = False, overwrite = True, no_decimate = True, verbose = VERBOSE_LVL)
    print("bem")
            
    coreg = mne.coreg.Coregistration(info, subj_name, anatomy_path, fiducials = "auto")
    coreg.fit_fiducials()
    coreg.fit_icp(n_iterations = 100, nasion_weight = 2., verbose = VERBOSE_LVL)
    coreg.omit_head_shape_points(distance = 5. / 1000)
    coreg.fit_icp(n_iterations = 100, nasion_weight = 10., verbose = VERBOSE_LVL)
    print("coreg")
        
    fwd = mne.make_forward_solution(info = info, trans = coreg.trans, src = src_space, bem = bem_solution, meg = True, eeg = False, mindist = 0.0, n_jobs = 1, verbose = VERBOSE_LVL)
    print("fwd")
    fwd = mne.convert_forward_solution(fwd, surf_ori = True, force_fixed = True, copy = True, use_cps = True, verbose = VERBOSE_LVL)
    print("rest")
    inv = mne.minimum_norm.make_inverse_operator(info, fwd, sensor_noise_cov, loose = "auto", depth = None,
                                                 fixed = True, rank = "full", use_cps = True, verbose = VERBOSE_LVL)
    print("inv"); state_flag.value = 2

def main():
    
    if (os.path.exists(ANATOMY_PATH + "/" + SUBJ_NAME) == False):
        prep()
        return
    
    # Scenario
    # 8 GB RAM available
    # 8 cores (means 6 available)
    # Szenario: 20 patients
    #
    # Manually check if more than 8GB of RAM are used go with the CPU count that sits just below for speed calculations
    
    #now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for par_job_cnt in np.arange(1, CPU_CNT + 1):
    #for par_job_cnt in np.arange(1, 2):
        print("Assessing job %i" % (par_job_cnt,))
        #=======================================================================
        # if (os.path.exists("../logs/" + MODE + "_" + SUBJ_NAME + "_" + str(par_job_cnt))):
        #     continue
        #=======================================================================
        
        running_flag = multiprocessing.Value('b', 1)
        state_flag = multiprocessing.Value('i', -1)
        mem_track_process = multiprocessing.Process(target = tests.tools.track_memory_usage, args = [running_flag,
                                                                                                     "../logs/" + MODE + "_" + SUBJ_NAME + "_" + str(par_job_cnt),
                                                                                                     state_flag])
        recon_processes = list()
        for proc_id in np.arange(0, par_job_cnt):
            anatomy_path = ANATOMY_PATH + "/" + str(proc_id)
            shutil.copytree(ANATOMY_PATH + "/" + SUBJ_NAME, anatomy_path + "/" + SUBJ_NAME + "_" + MODE)
            recon_process = multiprocessing.Process(target = recon_finnpy if MODE == "finnpy" else recon_mne, args = [SUBJ_NAME + "_" + MODE,
                                                                                                                      anatomy_path,
                                                                                                                      state_flag])
            recon_processes.append(recon_process)
             
        mem_track_process.start()
        time.sleep(10)
            
        for proc_id in np.arange(par_job_cnt):
            recon_processes[proc_id].start()
            
        for proc_id in np.arange(par_job_cnt): 
            recon_processes[proc_id].join()
            
        time.sleep(1)
        running_flag.value = 0
        mem_track_process.join()
    
        for proc_id in np.arange(0, par_job_cnt):    
            anatomy_path = ANATOMY_PATH + "/" + str(proc_id)    
            shutil.rmtree(anatomy_path)

#prep()
main()
#recon_finnpy(SUBJ_NAME)
#recon_mne(SUBJ_NAME)


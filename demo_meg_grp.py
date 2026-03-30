'''
Created on Mar 18, 2025

@author: voodoocode
'''

import threadpoolctl
import numpy as np
import os
import pickle
import time

import finnpy.file_io.load_brainvision_data as lbvd
import finnpy.src_rec.sen_cov
import finnpy.src_rec.subj_to_fsavg
import finnpy.src_rec.extract_anatomy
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

MISC_PATH = "/mnt/data/Professional/LMU/data/Finnpy20/misc/"
COV_PATH = "/mnt/data/Professional/LMU/data/Finnpy20/raw_data/meg_cov/"

FS_PATH = "/usr/local/freesurfer/7.4.1/"
#===============================================================================
# ANATOMY_PATH = "/mnt/data/Professional/LMU/data/Finnpy20/raw_data/anatomy/"
# SUBJ_NAME = "demo_pat"
# T1_PATH = "/mnt/data/Professional/LMU/data/Finnpy20/raw_data/scans/T1.mgz"
# FIF_FILE = "/mnt/data/Professional/UHN/projects/data/MEG-AD/recordings/sen/raw/al00102/a/tsss/01_tsss_1_OFF-1.fif"
#===============================================================================

ANATOMY_PATH = "/mnt/data/Professional/LMU/data/Finnpy20/raw_data/public_data/anatomy/"
SUBJ_NAME = "Z446"
T1_PATH = "/mnt/data/Professional/LMU/data/Finnpy20/raw_data/public_data/anatomy/Z446_2/mri/T1.mgz"
EMPTY_ROOM_FILE = "/mnt/data/Professional/LMU/data/Finnpy20/raw_data/public_data/raw/sub-emptyroom_ses-19140615_task-noise_meg.fif"
FIF_FILE = "/mnt/data/Professional/LMU/data/Finnpy20/raw_data/public_data/raw/sub-Z446_task-vowels_run-01_meg.fif"

TMP_PATH = "tmp_files/new/"

def get_data():
    raw_data = dm.load("/mnt/data/Professional/LMU/data/Finnpy20/raw_data/meg_data/01_tsss_1_OFF-1/data")[:, 0, :]
    meta = dm.load("/mnt/data/Professional/LMU/data/Finnpy20/raw_data/meg_data/01_tsss_1_OFF-1/meta")
    
    empty_room_data = np.load("/mnt/data/Professional/LMU/data/Finnpy20/raw_data/meg_data/empty_room/data.npy")
    meta_file = open("/mnt/data/Professional/LMU/data/Finnpy20/raw_data/meg_data/empty_room/meta.pkl", "rb"); empty_room_meta = pickle.load(meta_file); meta_file.close()
    
    return (raw_data, meta["fs"], meta["ch_names"], meta["ch_types"], 
            empty_room_data, empty_room_meta)

def main():
    threadpoolctl.threadpool_limits(1, user_api='blas')
    
    pat_data = list()
    grp_data = list()
    atlas_data = list()
    
    rep_cnt = 1
    show_avg = 0
    
    for plt_idx in range(rep_cnt):
        (sensor_data, fs, ch_names, ch_types, empty_room_data, empty_room_meta) = get_data()
        sensor_data = sensor_data[:, int(fs * 10 * (plt_idx + 0)):int(fs * 10 * (plt_idx + 1))]
        
        start_s = 30
        offset_s = 10
        empty_room_data = empty_room_data[:, int(fs * (start_s + offset_s * (plt_idx + 0))):int(fs * (start_s + offset_s * (plt_idx + 1)))]
        
        #########################################
        # Need to make an evaluation            #
        # 1) Unity matrix                       #
        # 2) Filter out frequencies of interest #
        # 3) Central elements only              #
        #########################################
        sen_cov = finnpy.src_rec.sen_cov.run(empty_room_data.T, empty_room_meta["fs"], "MEG",
                                             empty_room_meta["ch_names"], empty_room_meta["coil_types"], 
                                             fast_eigendecomp_path = "/mnt/data/Professional/projects/finnpy/latest/finnpy_ext_eigen_decomp/Debug/libfinnpy_ext_eigen_decomp.so",
                                             float_sz = 64)
        #noise_sz = .025/24; sen_cov.evecs += np.random.random(sen_cov.evecs.shape) * noise_sz - noise_sz / 2
        #noise_sz = .025/4; sen_cov.evecs += np.random.random(sen_cov.evecs.shape) * noise_sz - noise_sz / 2
        
        
        #finnpy.src_rec.extract_anatomy.init_paths(FS_PATH, ANATOMY_PATH)
        #finnpy.src_rec.extract_anatomy.extract_mri_anatomy(ANATOMY_PATH, SUBJ_NAME, T1_PATH, overwrite = overwrite_fs_extract)
        #finnpy.src_rec.extract_anatomy.extract_skull_skin(ANATOMY_PATH, SUBJ_NAME, preflood_height = 25, overwrite = overwrite_ws_extract)
        #finnpy.src_rec.extract_anatomy.calc_head_model(ANATOMY_PATH, SUBJ_NAME)
        #finnpy.src_rec.subj_to_fsavg.prepare(FS_PATH, ANATOMY_PATH, SUBJ_NAME) # Not needed here as demo uses FS average already
        
        
        if (os.path.exists(TMP_PATH + "meg_coreg") == False):
            (coreg, _) = finnpy.src_rec.coreg.run(SUBJ_NAME, ANATOMY_PATH, "MEG", rec_info = FIF_FILE)
            dm.save(coreg, TMP_PATH + "meg_coreg")
        else:
            coreg = dm.load(TMP_PATH + "meg_coreg")
        #finnpy.src_rec.coreg.plot_coregistration(coreg, "MEG", ANATOMY_PATH, SUBJ_NAME, meg_data_path = "/mnt/data/Professional/UHN/projects/data/MEG-AD/recordings/sen/raw/al00102/a/tsss/01_tsss_1_OFF-1.fif")
        #quit()    
        
        if (os.path.exists(TMP_PATH + "meg_bem_mdl") == False):
            bem_mdl = finnpy.src_rec.bem_mdl.run(FS_PATH, ANATOMY_PATH, SUBJ_NAME, "MEG", coreg)
            dm.save(bem_mdl, TMP_PATH + "meg_bem_mdl")
        else:
            bem_mdl = dm.load(TMP_PATH + "meg_bem_mdl")
            
        if (os.path.exists(TMP_PATH + "meg_cort_mdl") == False):
            cort_mdl = finnpy.src_rec.cort_mdl.get(ANATOMY_PATH, SUBJ_NAME, "MEG", coreg, bem_mdl)
            dm.save(cort_mdl, TMP_PATH + "meg_cort_mdl")
        else:
            cort_mdl = dm.load(TMP_PATH + "meg_cort_mdl")
        
        if (os.path.exists(TMP_PATH + "meg_fwd_sol") == False):
            fwd_sol = finnpy.src_rec.fwd_mdl.compute(bem_mdl, cort_mdl, coreg, "MEG", FIF_FILE)
            dm.save(fwd_sol, TMP_PATH + "meg_fwd_sol")
        else:
            fwd_sol = dm.load(TMP_PATH + "meg_fwd_sol")
    
        if (os.path.exists(TMP_PATH + "meg_rest_fwd_sol") == False):
            rest_fwd_sol = finnpy.src_rec.fwd_mdl.restrict(cort_mdl, fwd_sol, coreg)
            dm.save(rest_fwd_sol, TMP_PATH + "meg_rest_fwd_sol")
        else:
            rest_fwd_sol = dm.load(TMP_PATH + "meg_rest_fwd_sol")
        
        inv_mdl = finnpy.src_rec.inv_mdl.compute(sen_cov, rest_fwd_sol, "MEG", FIF_FILE)
        
        if (os.path.exists(TMP_PATH + "meg_subj_to_fsavg_mdl") == False):
            subj_to_fsavg_mdl = finnpy.src_rec.subj_to_fsavg.compute(cort_mdl, ANATOMY_PATH, SUBJ_NAME, FS_PATH, False)
            dm.save(subj_to_fsavg_mdl, TMP_PATH + "meg_subj_to_fsavg_mdl")
        else:
            subj_to_fsavg_mdl = dm.load(TMP_PATH + "meg_subj_to_fsavg_mdl")
        
        
        sensor_data[ch_names.index("MEG2231"), :] += 10000
        #sensor_data[ch_names.index("MEG1343"), :] -= 10000
        
        #sensor_data[ch_names.index("MEG1341"), :] -= 10000
        #sensor_data[ch_names.index("MEG1342"), :] -= 10000
        #sensor_data[ch_names.index("MEG2413"), :] -= 10000
        
        #=======================================================================
        # val = (np.max(sensor_data) - np.min(sensor_data))*.004
        # sensor_data[ch_names.index("MEG2211"), :] += val
        # sensor_data[ch_names.index("MEG2212"), :] -= val
        # sensor_data[ch_names.index("MEG2213"), :] -= val
        #=======================================================================
        
        src_data = finnpy.src_rec.inv_mdl.apply(sensor_data, inv_mdl)
        src_fsavg_data = finnpy.src_rec.subj_to_fsavg.apply(subj_to_fsavg_mdl, src_data)
        (src_avg_data, morphed_channels, region_names) = finnpy.src_rec.avg_src_reg.run(src_fsavg_data, subj_to_fsavg_mdl, FS_PATH)
        
        #=======================================================================
        # src_fsavg_data[np.asarray(morphed_channels[region_names.index("lh_postcentral")], dtype = int)] += 10000
        # tmp_data = np.dot(rest_fwd_sol, src_fsavg_data)
        # tmp_data = np.sum(tmp_data, axis = 1)
        # print(np.asarray(ch_names)[np.asarray(np.argwhere(tmp_data < (-0.5*1e6)).squeeze(), dtype = int)])
        # print(np.asarray(ch_names)[np.asarray(np.argwhere(tmp_data > (+0.5*1e6)).squeeze(), dtype = int)])
        #=======================================================================
        
        pat_data.append(np.mean(np.abs(src_data), axis = 1))
        grp_data.append(np.mean(np.abs(src_fsavg_data), axis = 1))
        atlas_data.append(np.mean(np.abs(src_avg_data), axis = 1))
        
        print("Data idx %i" % plt_idx)
    
    pat_data.append(np.sum(np.asarray(pat_data), axis = 0)/rep_cnt)
    grp_data.append(np.sum(np.asarray(grp_data), axis = 0)/rep_cnt)
    atlas_data.append(np.sum(np.asarray(atlas_data), axis = 0)/rep_cnt)
    
    plots = list()
    for plt_idx in range(rep_cnt + show_avg):
        pl = psr.plot_subj_space(cort_mdl, pat_data[plt_idx], "MEG", FIF_FILE, coreg, None, show = False); plots.append(pl)
        pl = psr.plot_fsavg_space(subj_to_fsavg_mdl, grp_data[plt_idx], "MEG", FIF_FILE, coreg, None, show = False); plots.append(pl)
        pl = psr.plot_reg_avg(subj_to_fsavg_mdl, morphed_channels, atlas_data[plt_idx], "MEG", FIF_FILE, coreg, None, show = False); plots.append(pl)
        
        print("Plot idx %i" % plt_idx)
    
    for plot in plots:
        plot.show(auto_close = False)
        
    while (True):
        for plot in plots:
            plot.render()
        time.sleep(.01)
    
    #===========================================================================
    # import matplotlib.pyplot as plt
    # plt.bar(region_names, np.sum(np.abs(src_avg_data), axis = 1))
    # plt.xticks(rotation=25)
    # plt.show()
    #===========================================================================
    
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












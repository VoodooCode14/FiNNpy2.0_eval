'''
Created on Mar 17, 2026

@author: voodoocode
'''

import numpy as np

PATH = "/mnt/data/Professional/LMU/code/source_reconstruction_21/logs/"
MODE = ["finnpy", "mne", "finnpyx"]
SUBJ_NAME = ["MNE", "MNE", "MNE"]

def main():
    
    for idx in range(3):
        for thread_cnt in (range(1, 17)):
            file = open(PATH + MODE[idx] + "_" + SUBJ_NAME[idx] + "_" + str(thread_cnt) + ".log", "r")
            
            mems = {-1: list(), 0: list(), 1: list(), 2: list(), 3: list()}
            times = {-1: list(), 0: list(), 1: list(), 2: list(), 3: list()}
            for line in file.readlines():
                if (len(line) > 0):
                    (state, mem, time) = line.split("\t")
                    state = int(state)
                    mems[state].append(int(mem))
                    times[state].append(int(time))
                
            mem_diff = np.mean(mems[2]) - np.mean(mems[1])
            time_diff = (times[2][-1] - times[2][0]) - (times[1][-1] - times[1][0])
            
            print(MODE[idx], thread_cnt,
                  mem_diff / 1e9, # In GB
                  time_diff / 1e9 / 60 # in m
                  )
            
            file.close()
    
    
main()

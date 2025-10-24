'''
Created on Jul 10, 2025

@author: voodoocode
'''

import psutil
import time

def track_memory_usage(is_running, log_name):
    
    memory_usage = list()
    times = list()
    while(is_running.value):
        ram = psutil.virtual_memory()
        memory_usage.append(ram.used)
        times.append(time.time_ns())
        time.sleep(.1)
    
    fp = open(log_name + ".log", "w")
    for (idx, _) in enumerate(memory_usage):
        fp.write(str(memory_usage[idx]) + "\t" + str(times[idx]) + "\n")
    fp.close()

def get_memory_usage():
    ram = psutil.virtual_memory()
    print("RAM used (GB):", round(ram.used / 1e9, 2))
    print("RAM used (GB):", round(ram.total / 1e9, 2))

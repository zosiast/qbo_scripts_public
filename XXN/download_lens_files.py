#!/usr/bin/env python
""" 
Python script to download selected files from rda.ucar.edu.
After you save the file, don't forget to make it executable
i.e. - "chmod 755 <name_of_script>"
"""
import sys, os
from urllib.request import build_opener
import numpy as np
from datetime import date

opener = build_opener()

save_dir = '/div/no-backup-nac/users/zofias/CESM2-LENS/weather_data/7cluster_background/'
log_file = f'/div/nac/users/zofias/XXN/skipped_files_{date.today()}.txt'
error_only_log_file = f'/div/nac/users/zofias/XXN/undownloaded_files_{date.today()}.txt'

filelist = np.load('/div/nac/users/zofias/XXN/filelist_to_read_cesm2lens_7clusterbackground_2_PSL.npy').tolist()

#code modified to skip if file is already there, and to move on if error found 

with open(log_file, 'a') as log, open(error_only_log_file, 'a') as err_log:
    for file in filelist:
        ofile = os.path.basename(file)
        save_path = f'{save_dir}/{ofile}'
        
        # Check if file already exists
        if os.path.isfile(save_path):
            sys.stdout.write(f"{ofile} already exists, skipping\n")
            sys.stdout.flush()
            log.write(f"{ofile} - already exists\n")
            continue
        
        try:
            sys.stdout.write("downloading " + ofile + " ... ")
            sys.stdout.flush()
            infile = opener.open(file)
            outfile = open(save_path, "wb")
            outfile.write(infile.read())
            outfile.close()
            sys.stdout.write("done\n")
        except Exception as e:
            sys.stdout.write(f"error: {e}, skipping\n")
            sys.stdout.flush()
            log.write(f"{ofile} - error: {e}\n")
            err_log.write(f"{file}\n")
            continue


'''
#original downloaded code
for file in filelist:
    ofile = os.path.basename(file)
    sys.stdout.write("downloading " + ofile + " ... ")
    sys.stdout.flush()
    infile = opener.open(file)
    outfile = open(f'{save_dir}/{ofile}', "wb")
    outfile.write(infile.read())
    outfile.close()
    sys.stdout.write("done\n")
'''
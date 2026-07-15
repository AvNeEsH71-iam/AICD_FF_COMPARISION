# Setup
import numpy as np
from Scripts.Rg_frame_sort import Rg_sort
from Parameters import work_dir, nr_frames
Rg_range, frame_list = Rg_sort()

def SAXS_gen_Rg():
    # SAXS spectra generation
    counter_2 = 0
    for List in frame_list:
        counter_1 = 0
        for entry in List:
            if entry < nr_frames:
                file = work_dir + 'frame' + str(entry) + '.int'
                q, I = np.genfromtxt(file, unpack=True, skip_header=1, usecols=(0, 1))
                if counter_1 == 0:
                    I_sum = I
                else:
                    I_sum = I_sum + I
                counter_1 = counter_1 + 1
        I_sum = I_sum/counter_1

    # Saving file
        with open(work_dir + str(Rg_range[counter_2]) + 'Å.dat', 'w') as file:
            counter_3 = 0
            for i in I_sum:
                file.write(str(q[counter_3]) + ' ' + str(I_sum[counter_3]) + '\n')
                counter_3 = counter_3 + 1
        file.close()
        counter_2 = counter_2 + 1

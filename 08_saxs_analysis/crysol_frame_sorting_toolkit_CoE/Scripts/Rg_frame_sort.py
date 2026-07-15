# Imports
import numpy as np
from Parameters import work_dir

def Rg_sort():
    # File input
    file = work_dir + 'Rg.xvg'
    Rg_frames = (np.genfromtxt(file, unpack=True, skip_header=27, usecols=1)) * 10

    # Defining Rg range
    Rg_range = []
    for r in Rg_frames:
        if int(r) not in Rg_range:
            Rg_range.append(int(r))
    Rg_range.sort()

    # Counting frames
    frame_list = []
    for Rg in Rg_range:
        counter = 0
        frames = []
        for r in Rg_frames:
            if int(r) == Rg:
                frames.append(counter)
            counter = counter + 1
        frame_list.append(frames)
    print('Rg range in Å: ' + str(Rg_range))

    # Creating frame distribution
    dist_list = []
    for List in frame_list:
        dist_list.append(len(List))
    print('Frame per Rg group: ' + str(dist_list))

    # Writing frame index file
    with open(work_dir + 'frames.ndx', 'w') as index:
        counter1 = 0
        for Rg in Rg_range:
            index.write('[' + str(Rg_range[counter1]) + ']' + '\n')
            counter2 = 0
            for frame in frame_list[counter1]:
                if counter2 == 6:
                    index.write('    ' + str(frame + 1) + '\n')
                    counter2 = 0
                else:
                    index.write('    ' + str(frame + 1))
                    counter2 = counter2 + 1
            index.write('\n')
            counter1 = counter1 + 1
    index.close()

    # Writing distribution file
    with open(work_dir + 'dist.dat', 'w') as dist:
        counter = 0
        for Rg in Rg_range:
            dist.write(str(Rg_range[counter]) + ' ' + str(dist_list[counter]) + '\n')
            counter = counter + 1
    dist.close()
    return Rg_range, frame_list

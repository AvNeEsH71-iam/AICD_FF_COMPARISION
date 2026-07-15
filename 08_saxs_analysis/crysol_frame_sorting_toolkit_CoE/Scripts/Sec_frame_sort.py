# Imports
from Parameters import work_dir
from Parameters import pep_length

def sec_sort():
    # Determining percent
    file = open(work_dir + 'dssp.dat', 'r')
    Lines = file.readlines()
    frame_list = [[], [], [], [], [], [], [], [], [], []]
    percent = []
    counter1 = 0
    for line in Lines:
        counter2 = 0
        for letter in line:
            if letter == '~':
                counter2 = counter2 + 1
        addition = (int(((pep_length - counter2) / pep_length) * 100), counter1)
        percent.append(addition)
        counter1 = counter1 + 1

    # Sorting
    for element in percent:
        current = str(element[0])
        if len(current) == 1:
            frame_list[0].append(element[1])
        elif len(current) == 2:
            if current[0] == '1':
                frame_list[1].append(element[1])
            elif current[0] == '2':
                frame_list[2].append(element[1])
            elif current[0] == '3':
                frame_list[3].append(element[1])
            elif current[0] == '4':
                frame_list[4].append(element[1])
            elif current[0] == '5':
                frame_list[5].append(element[1])
            elif current[0] == '6':
                frame_list[6].append(element[1])
            elif current[0] == '7':
                frame_list[7].append(element[1])
            elif current[0] == '8':
                frame_list[8].append(element[1])
            elif current[0] == '9':
                frame_list[9].append(element[1])

    # Index file creation
    names = ['0%', '10%', '20%', '30%', '40%', '50%', '60%', '70%', '80%', '90%']
    with open(work_dir + 'frames_sec.ndx', 'w') as index:
        counter1 = 0
        for List in frame_list:
            index.write('[' + str(names[counter1]) + ']' + '\n')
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

    # Writing distribution file
    with open(work_dir + 'dist_sec.dat', 'w') as dist:
        counter = 0
        for List in frame_list:
            dist.write(str(names[counter]) + ' ' + str(len(List)) + '\n')
            counter = counter + 1
    dist.close()

    # Printing results
    dist_list = []
    for List in frame_list:
        dist_list.append(len(List))
    print('Percentage groups: ' + str(names))
    print('Frames per group: ' + str(dist_list))

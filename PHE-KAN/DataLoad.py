import numpy as np
import scipy
import torch

def load_datasets(train_size, x):
    seismic_sets = []
    label_sets = []

    for i in range(x, x+train_size):
        filename_s = ''.format(str(i))
        print("Reading: {}".format(filename_s))
        t = np.load(filename_s)
        seismic_sets.append(t)

        filename_v = ''.format(str(i))
        print("Reading: {}".format(filename_v))
        t = np.load(filename_v)
        label_sets.append(t)

    seismic_sets = np.vstack(seismic_sets)
    label_sets = np.vstack(label_sets)

    return seismic_sets, label_sets

def single_read_npyfile(readIDs):

    # Determine the seismic data path in the dataset
    filename_seis = ''.format(readIDs[0])
    print("Reading: {}".format(filename_seis))
    # Determine the velocity model path in the dataset
    filename_label = ''.format(readIDs[0])
    print("Reading: {}".format(filename_label))

    se_data = np.load(filename_seis)[readIDs[1]]
    vm_data = np.load(filename_label)[readIDs[1]][0]

    return se_data, vm_data


def load_seg(train_size, x):
    data_set = np.zeros([train_size, 29, 400, 301])
    label_set = np.zeros([train_size, 1, 201, 301])

    for indx, i in enumerate(range(x, x + train_size)):

        # Load Seismic Data
        filename_seis = 'seismic{}.mat'.format(i)
        # filename_seis = 'E:/SimulateData/seismic/georec{}.mat'.format(i)
        print("Reading: {}".format(filename_seis))
        sei_data = scipy.io.loadmat(filename_seis)["data"]
        # (400, 301, 29) -> (29, 400, 301)
        sei_data = sei_data.swapaxes(0, 2)
        sei_data = sei_data.swapaxes(1, 2)
        for ch in range(29):
            data_set[indx, ch, ...] = sei_data[ch, ...]

        # Load Velocity Model
        filename_label = 'vmodel{}.mat'.format(i)
        # filename_label = 'E:/SimulateData/vmodel/vmodel{}.mat'.format(i)
        print("Reading: {}".format(filename_label))
        vm_data = scipy.io.loadmat(filename_label)["data"]
        label_set[indx, 0, ...] = vm_data

    return data_set, label_set

def single_read_matfile(readID):
    '''
    Single read seismic gathers and velocity models for .mat file

    :param dataset_dir:             Path to the dataset
    :param seismic_data_size:       Size of the seimic data
    :param velocity_model_size:     Size of the velocity model
    :param readID:                  The ID number of the selected data
    :param train_or_test:           Whether the read data is used for training or testing ("train" or "test")
    :param data_channels:           The total number of channels read into the data itself
    :return:                        a triplet: (seismic data, velocity model, contour of velocity model)
                                    Among them, the dimensions of seismic data, velocity model and contour of velocity model are
                                    (channel, width, height), (width, height) and (width, height) respectively
    '''
    filename_seis = 'seismic{}.mat'.format(readID)
    # filename_seis = 'E:/SimulateData/seismic/georec{}.mat'.format(readID)
    print("Reading: {}".format(filename_seis))
    filename_label = 'vmodel{}.mat'.format(readID)
    # filename_label = 'E:/SimulateData/vmodel/vmodel{}.mat'.format(readID)
    print("Reading: {}".format(filename_label))

    se_data = scipy.io.loadmat(filename_seis)
    se_data = np.float32(se_data["data"].reshape([400, 301, 29]))
    vm_data = scipy.io.loadmat(filename_label)
    vm_data = np.float32(vm_data["data"].reshape(201, 301))

    # (400, 301, 29) -> (29, 400, 301)
    se_data = se_data.swapaxes(0, 2)
    se_data = se_data.swapaxes(1, 2)

    return np.array([se_data]), np.array([vm_data])

def load_initial_model(train_size, x):
    initial_sets = []
    for i in range(x, x+train_size):
        filename_v = 'model{}.npy'.format(str(i))
        print("Reading: {}".format(filename_v))
        t = np.load(filename_v)
        initial_sets.append(t)

    initial_sets = np.vstack(initial_sets)

    return  initial_sets


def load_single_initial(readIDs):
    filename_label = 'model{}.npy'.format(readIDs[0])
    print("Reading: {}".format(filename_label))

    initial_data = np.load(filename_label)[readIDs[1]][0]

    return initial_data

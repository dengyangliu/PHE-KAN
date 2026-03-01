from net.KAN_initial6 import KANModel
import time
from utils import *
from DataLoad import *
from math import ceil
import torch.utils.data as data_utils
import lpips

# mpl.use('TkAgg')

print("The external .pkl model is about to be imported")
print("Read file: model.pkl")

model = torch.load('model.pkl')
net = KANModel()

device = torch.device("cuda")
try:  # Attempt to do a network read
    net.load_state_dict(model)
except RuntimeError:
    print("This model is obtained by multi-GPU training...")
    from collections import OrderedDict

    new_state_dict = OrderedDict()

    for k, v in model.items():
        name = k[7:]  # 7 is the length of the module
        new_state_dict[name] = v

    net.load_state_dict(new_state_dict)
net = net.to(device)

def single_test():
    readIDs = [50, 399]
    seismic_data, velocity_model = single_read_npyfile(readIDs)

    initial_model = load_single_initial([readIDs[0]-48, readIDs[1]])
    initial_model = np.array([initial_model])
    pain_openfwi_velocity_model(np.min(velocity_model) + initial_model[0] * (np.max(velocity_model) - np.min(velocity_model)), np.min(velocity_model), np.max(velocity_model))

    max_velocity, min_velocity = np.max(velocity_model), np.min(velocity_model)
    velocity_model = (velocity_model - np.min(velocity_model)) / (np.max(velocity_model) - np.min(velocity_model))
    pain_openfwi_velocity_model(min_velocity + velocity_model * (max_velocity - min_velocity), min_velocity, max_velocity)
    seismic_data_tensor = torch.from_numpy(np.array([seismic_data])).float()
    initial_model = torch.from_numpy(np.array([initial_model])).float()

    if torch.cuda.is_available():
        seismic_data_tensor = seismic_data_tensor.cuda(non_blocking=True)
        initial_model = initial_model.cuda(non_blocking=True)
    net.eval()
    cur_node_time = time.time()
    v_predict_tensor = net(seismic_data_tensor, initial_model)
    time_elapsed = time.time() - cur_node_time

    predicted_vmod = v_predict_tensor.cpu().detach().numpy()[0][0]  # (1, 1, X, X)
    predicted_vmod = np.where(predicted_vmod > 0.0, predicted_vmod, 0.0)  # Delete bad points

    mse = run_mse(predicted_vmod, velocity_model)
    mae = run_mae(predicted_vmod, velocity_model)

    print('MSE: %.6f\nMAE: %.6f\n' % (mse, mae))
    print("Time-consuming testing of a sample: {:.6f}".format(time_elapsed))

    minV = np.min(min_velocity + velocity_model * (max_velocity - min_velocity))
    maxV = np.max(min_velocity + velocity_model * (max_velocity - min_velocity))

    pain_openfwi_velocity_model(min_velocity + predicted_vmod * (max_velocity - min_velocity), minV, maxV)

def batch_test():
    TestSize = 6000
    BatchSize = 1

    print("---------------------------------")
    print("· Loading the datasets...")

    data_set, label_set = load_datasets(ceil(TestSize / 500), 97)
    initial_set = load_initial_model(ceil(TestSize / 500), 1)
    initial_set = np.array(initial_set)

    print("Normalization in progress...")
    for i in range(data_set.shape[0]):
        vm = label_set[i][0]
        label_set[i][0] = (vm - np.min(vm)) / (np.max(vm) - np.min(vm))

    seis_and_vm = data_utils.TensorDataset(torch.from_numpy(data_set).float(),
                                           torch.from_numpy(label_set).float(),
                                           torch.from_numpy(initial_set).float())
    seis_and_vm_loader = data_utils.DataLoader(seis_and_vm, batch_size=BatchSize, shuffle=False)

    mse_record = np.zeros((1, TestSize), dtype=float)
    mae_record = np.zeros((1, TestSize), dtype=float)
    uqi_record = np.zeros((1, TestSize), dtype=float)
    lpips_record = np.zeros((1, TestSize), dtype=float)
    ssim_record = np.zeros((1, TestSize), dtype=float)

    counter = 0

    lpips_object = lpips.LPIPS(net='alex', version="0.1")

    cur_node_time = time.time()
    for i, (seis_image, gt_vmodel, initial) in enumerate(seis_and_vm_loader):
        if torch.cuda.is_available():
            seis_image = seis_image.cuda(non_blocking=True)
            gt_vmodel = gt_vmodel.cuda(non_blocking=True)
            initial = initial.cuda(non_blocking=True)

        # Prediction
        net.eval()
        outputs = net(seis_image, initial)

        # Both target labels and prediction tags return to "numpy"
        pd_vmodel = outputs.cpu().detach().numpy()
        pd_vmodel = np.where(pd_vmodel > 0.0, pd_vmodel, 0.0)   # Delete bad points
        gt_vmodel = gt_vmodel.cpu().detach().numpy()

        # Calculate MSE, MAE, UQI and LPIPS of the current batch
        for k in range(BatchSize):

            pd_vmodel_of_k = pd_vmodel[k, 0, :, :]
            gt_vmodel_of_k = gt_vmodel[k, 0, :, :]

            mse_record[0, counter]   = run_mse(pd_vmodel_of_k, gt_vmodel_of_k)
            mae_record[0, counter]   = run_mae(pd_vmodel_of_k, gt_vmodel_of_k)
            uqi_record[0, counter]   = run_uqi(gt_vmodel_of_k, pd_vmodel_of_k)
            lpips_record[0, counter] = run_lpips(gt_vmodel_of_k, pd_vmodel_of_k, lpips_object)
            ssim_record[0, counter] = run_ssim(gt_vmodel_of_k, pd_vmodel_of_k)

            print('The %d testing MSE: %.6f\tMAE: %.6f\tLPIPS: %.6f\tUQI: %.6f\tSSIM: %.6f' %
                  (counter, mse_record[0, counter], mae_record[0, counter],
                   lpips_record[0, counter], uqi_record[0, counter], ssim_record[0, counter]))
            counter = counter + 1
    time_elapsed = time.time() - cur_node_time

    print("The average of MSE: {:.6f}".format(mse_record.mean()))
    print("The average of MAE: {:.6f}".format(mae_record.mean()))
    print("The average of LIPIS: {:.6f}".format(lpips_record.mean()))
    print("The average of UQI: {:.6f}".format(uqi_record.mean()))
    print("The average of SSIM: {:.6f}".format(ssim_record.mean()))
    print("-----------------")
    print("Time-consuming testing of batch samples: {:.6f}".format(time_elapsed))
    print("Average test-consuming per sample: {:.6f}".format(time_elapsed / TestSize))


single_test()
batch_test()






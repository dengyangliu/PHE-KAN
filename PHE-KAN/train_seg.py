import torch.utils.data as data_utils
from DataLoad import *
import time
from net.KAN_SEG import KANModel
from utils import *

Trainsize = 130
Epochs = 70
BatchSize = 3
device = torch.device("cuda")
device_ids = [0]
LearnRate = 0.001

step = Trainsize/BatchSize
start = time.time()
save_times = 7
save_epoch = Epochs // save_times

#model = torch.load('model.pkl')
net = KANModel()
# try:  # Attempt to do a network read
#     net.load_state_dict(model)
# except RuntimeError:
#     print("This model is obtained by multi-GPU training...")
#     from collections import OrderedDict
#
#     new_state_dict = OrderedDict()
#
#     for k, v in model.items():
#         name = k[7:]  # 7 is the length of the module
#         new_state_dict[name] = v
#
#     net.load_state_dict(new_state_dict)

if torch.cuda.is_available():
    print('CUDA is available')
    net = torch.nn.DataParallel(net, device_ids=device_ids).cuda()

optimizer = torch.optim.Adam(net.parameters(), lr=LearnRate)
criterion = nn.MSELoss()

print("---------------------------------")
print("· Loading the datasets...")

data_set, label_set = load_seg(Trainsize, 1)

filename_initial = 'E'
print("Reading: {}".format(filename_initial))
initial_set = np.load(filename_initial)


seis_and_vm = data_utils.TensorDataset(torch.from_numpy(data_set).float(),
                                       torch.from_numpy(label_set).float(),
                                       torch.from_numpy(initial_set).float())
seis_and_vm_loader = data_utils.DataLoader(seis_and_vm, batch_size=BatchSize, shuffle=False)

train_loss = []
for epoch in range(Epochs):
    cur_epoch_loss = 0.0
    cur_node_time = time.time()
    for i, (data, label, initial) in enumerate(seis_and_vm_loader):
        iteration = epoch*step+i+1

        if torch.cuda.is_available():
            data = data.cuda(non_blocking=True)
            label = label.cuda(non_blocking=True)

        optimizer.zero_grad()
        net.train()
        output = net(data, initial)

        loss = criterion(output, label)
        cur_epoch_loss += loss.item()

        loss.backward()

        optimizer.step()

        if iteration % 1 == 0:
            print('Epochs: {}/{}, Iteration: {}/{} --- Training Loss:{:.6f} --- Learning Rate:{:.12f}'
                  .format(epoch + 1, Epochs, iteration, step * Epochs, loss.item(), optimizer.param_groups[0]['lr']))

    if (epoch + 1) % 1 == 0:
        train_loss.append(cur_epoch_loss/i)
        time_elapsed = time.time() - cur_node_time
        print('[SPFL-KAN] Epochs consuming time: {:.0f}m {:.0f}s --- Loss{:.6f}:'.format(time_elapsed // 60, time_elapsed % 60, cur_epoch_loss/i))

    if (epoch + 1) % save_epoch == 0:
        last_model_save_path = 'model{}.pkl'.format(str(epoch + 31))
        torch.save(net.state_dict(), last_model_save_path)
        print('[KAN_input_Net] Trained model saved: %d percent completed' % int((epoch + 1) * 100 / Epochs))

print('Finish!')
print(train_loss)
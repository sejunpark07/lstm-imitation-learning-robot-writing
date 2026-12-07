import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.init as init

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

task_index = 1;
if task_index == 1:
    robot_data = pd.read_csv("../data/preprocessing_data/task1/train_data_68_0.05.csv", encoding='CP949')
elif task_index == 2:
    robot_data = pd.read_csv("../data/preprocessing_data/task2/train_data_64_0.05.csv", encoding='CP949')

print(robot_data)

data_1 = robot_data[["temp_x_1"]].squeeze().to_numpy()
data_2 = robot_data[["temp_x_2"]].squeeze().to_numpy()
data_3 = robot_data[["temp_x_3"]].squeeze().to_numpy()
data_4 = robot_data[["temp_x_4"]].squeeze().to_numpy()
data_5 = robot_data[["temp_x_5"]].squeeze().to_numpy()
data_6 = robot_data[["temp_x_6"]].squeeze().to_numpy()
data_7 = robot_data[["temp_x_7"]].squeeze().to_numpy()
data_8 = robot_data[["temp_x_8"]].squeeze().to_numpy()

plt.plot(data_1)
plt.plot(data_2)
plt.plot(data_3)
plt.plot(data_4)
plt.plot(data_5)
plt.plot(data_6)
plt.plot(data_7)
plt.plot(data_8)
plt.show()

time_len = 5
data_num = np.size(data_1)

for i in range(data_num - time_len):
    if i == 0:
        input_1_temp = data_1[i:i + time_len]
        target_1_temp = data_1[i + 1:i + time_len + 1]

        input_2_temp = data_2[i:i + time_len]
        target_2_temp = data_2[i + 1:i + time_len + 1]

        input_3_temp = data_3[i:i + time_len]
        target_3_temp = data_3[i + 1:i + time_len + 1]

        input_4_temp = data_4[i:i + time_len]
        target_4_temp = data_4[i + 1:i + time_len + 1]

        input_5_temp = data_5[i:i + time_len]
        target_5_temp = data_5[i + 1:i + time_len + 1]

        input_6_temp = data_6[i:i + time_len]
        target_6_temp = data_6[i + 1:i + time_len + 1]

        input_7_temp = data_7[i:i + time_len]
        target_7_temp = data_7[i + 1:i + time_len + 1]

        input_8_temp = data_8[i:i + time_len]
        target_8_temp = data_8[i + 1:i + time_len + 1]
    else:
        input_1_temp = np.vstack([input_1_temp, data_1[i:i + time_len]])
        target_1_temp = np.vstack([target_1_temp, data_1[i + 1:i + time_len + 1]])

        input_2_temp = np.vstack([input_2_temp, data_2[i:i + time_len]])
        target_2_temp = np.vstack([target_2_temp, data_2[i + 1:i + time_len + 1]])

        input_3_temp = np.vstack([input_3_temp, data_3[i:i + time_len]])
        target_3_temp = np.vstack([target_3_temp, data_3[i + 1:i + time_len + 1]])

        input_4_temp = np.vstack([input_4_temp, data_4[i:i + time_len]])
        target_4_temp = np.vstack([target_4_temp, data_4[i + 1:i + time_len + 1]])

        input_5_temp = np.vstack([input_5_temp, data_5[i:i + time_len]])
        target_5_temp = np.vstack([target_5_temp, data_5[i + 1:i + time_len + 1]])

        input_6_temp = np.vstack([input_6_temp, data_6[i:i + time_len]])
        target_6_temp = np.vstack([target_6_temp, data_6[i + 1:i + time_len + 1]])

        input_7_temp = np.vstack([input_7_temp, data_7[i:i + time_len]])
        target_7_temp = np.vstack([target_7_temp, data_7[i + 1:i + time_len + 1]])

        input_8_temp = np.vstack([input_8_temp, data_8[i:i + time_len]])
        target_8_temp = np.vstack([target_8_temp, data_8[i + 1:i + time_len + 1]])

data_num = np.shape(target_1_temp)[0]
print(data_num)
print(np.shape(input_1_temp))

# input
input_1 = torch.from_numpy(input_1_temp).unsqueeze(2).type_as(torch.FloatTensor())
input_2 = torch.from_numpy(input_2_temp).unsqueeze(2).type_as(torch.FloatTensor())
input_3 = torch.from_numpy(input_3_temp).unsqueeze(2).type_as(torch.FloatTensor())
input_4 = torch.from_numpy(input_4_temp).unsqueeze(2).type_as(torch.FloatTensor())
input_5 = torch.from_numpy(input_5_temp).unsqueeze(2).type_as(torch.FloatTensor())
input_6 = torch.from_numpy(input_6_temp).unsqueeze(2).type_as(torch.FloatTensor())
input_7 = torch.from_numpy(input_7_temp).unsqueeze(2).type_as(torch.FloatTensor())
input_8 = torch.from_numpy(input_8_temp).unsqueeze(2).type_as(torch.FloatTensor())

# target
target_1 = torch.from_numpy(target_1_temp).unsqueeze(2).type_as(torch.FloatTensor())
target_2 = torch.from_numpy(target_2_temp).unsqueeze(2).type_as(torch.FloatTensor())
target_3 = torch.from_numpy(target_3_temp).unsqueeze(2).type_as(torch.FloatTensor())
target_4 = torch.from_numpy(target_4_temp).unsqueeze(2).type_as(torch.FloatTensor())
target_5 = torch.from_numpy(target_5_temp).unsqueeze(2).type_as(torch.FloatTensor())
target_6 = torch.from_numpy(target_6_temp).unsqueeze(2).type_as(torch.FloatTensor())
target_7 = torch.from_numpy(target_7_temp).unsqueeze(2).type_as(torch.FloatTensor())
target_8 = torch.from_numpy(target_8_temp).unsqueeze(2).type_as(torch.FloatTensor())

training_num = int(data_num*(5/5))
# test_num = int(data_num/5)
# training_num, test_num, training_num + test_num


training_input = np.concatenate((input_1[0:training_num],
                                 input_2[0:training_num],
                                 input_3[0:training_num],
                                 input_4[0:training_num],
                                 input_5[0:training_num],
                                 input_6[0:training_num],
                                 input_7[0:training_num],
                                 input_8[0:training_num]
                                ),2)

training_target = np.concatenate((target_1[0:training_num],
                                  target_2[0:training_num],
                                  target_3[0:training_num],
                                  target_4[0:training_num],
                                  target_5[0:training_num],
                                  target_6[0:training_num],
                                  target_7[0:training_num],
                                  target_8[0:training_num]
                                 ),2)
'''
test_input = np.concatenate((input_1[training_num:training_num+test_num],
                             input_2[training_num:training_num+test_num],
                             input_3[training_num:training_num+test_num],
                             input_4[training_num:training_num+test_num],
                             input_5[training_num:training_num+test_num],
                             input_6[training_num:training_num+test_num]
                            ),2)

test_target = np.concatenate((target_1[training_num:training_num+test_num],
                              target_2[training_num:training_num+test_num],
                              target_3[training_num:training_num+test_num],
                              target_4[training_num:training_num+test_num],
                              target_5[training_num:training_num+test_num],
                              target_6[training_num:training_num+test_num]
                             ),2)
'''
'''
def max_min(data):
    return (data - data.min())/ (data.max()-data.min())

print(training_input.max())
print(training_input.min())
print(training_target.max())
print(training_target.min())

training_input = max_min(training_input)
training_target = max_min(training_target)
test_input = max_min(test_input)
test_target = max_min(test_target)
'''


training_input = torch.from_numpy(training_input).type_as(torch.FloatTensor())
training_target = torch.from_numpy(training_target).type_as(torch.FloatTensor())
'''
test_input = torch.from_numpy(test_input).type_as(torch.FloatTensor())
test_target = torch.from_numpy(test_target).type_as(torch.FloatTensor())
'''

batch_size = training_num
seq_len = time_len
num_layers = 5
input_size = 8
hidden_size = 256
lr = 0.01
num_epochs = 1000


class RNN(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super(RNN, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.dense = nn.Linear(hidden_size, 8)

    def forward(self, inp, hidden, cell):
        output, (hidden, cell) = self.lstm(inp, (hidden, cell))
        output = self.dense(output)
        return output, hidden, cell

    def init_hidden_cell(self):
        hidden = torch.zeros(num_layers, batch_size, hidden_size)
        cell = torch.zeros(num_layers, batch_size, hidden_size)
        return hidden, cell

# gpu가 사용 가능한 경우에는 device를 gpu로 설정하고 불가능하면 cpu로 설정합니다.
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(device)

# Loss function & Optimizer
rnn = RNN(input_size,hidden_size, num_layers).to(device)

loss_func = nn.MSELoss()
optimizer = torch.optim.Adam(rnn.parameters(), lr=lr)

old_loss = 99999999
loss_arr = []
training_data_num = np.shape(training_input)[0]

for i in range(num_epochs):
    input = training_input[0 * batch_size:(1) * batch_size].to(device)
    for j in range(0, np.int64(training_data_num / batch_size)):
        optimizer.zero_grad()
        hidden, cell = rnn.init_hidden_cell()

        hidden = hidden.to(device)
        cell = cell.to(device)

        # input = training_input[j*batch_size:(j+1)*batch_size].to(device)
        target = training_target[j * batch_size:(j + 1) * batch_size].to(device)
        output, hidden, cell = rnn(input, hidden, cell)

        loss = loss_func(output, target)
        loss.backward()
        optimizer.step()

        input[:, 0:time_len - 1, :] = input[:, 1:time_len, :]
        input[:, time_len - 1:time_len, :] = output[:, time_len - 1:time_len, :].clone().detach()
        # input[:,0:4,:] = input[:,1:5,:]
        # input[:,4:5,:] = output[:,4:5,:].clone().detach()

    if i % 100 == 0:
        print('----------------')
        # print('output:'+str(output.squeeze()[0,7])+', GT:'+str(label[0]))
        print('epochs: ' + str(i))
        print(loss)
        loss_arr.append(loss.cpu().detach().numpy())
        print('----------------')

        with torch.no_grad():  # 기울기를 계산 하지 않음
            test_data_num = np.shape(training_input)[0]
            test_total = []
            input = training_input[0:batch_size].to(device)

            for j in range(0, np.int64(training_data_num / batch_size)):

                optimizer.zero_grad()
                hidden, cell = rnn.init_hidden_cell()

                hidden = hidden.to(device)
                cell = cell.to(device)

                # input = training_input[j*batch_size:(j+1)*batch_size].to(device)

                output, hidden, cell = rnn(input, hidden, cell)

                input[:, 0:time_len - 1, :] = input[:, 1:time_len, :]
                input[:, time_len - 1:time_len, :] = output[:, time_len - 1:time_len, :].clone().detach()

                # input[:,0:4,:] = input[:,1:5,:]
                # input[:,4:5,:] = output[:,4:5,:].clone().detach()

                test = output.cpu().detach().numpy()
                test = test.squeeze()

                if j == 0:
                    test_total = test
                else:
                    test_total = np.vstack([test_total, test])
        '''
        if old_loss > loss:            
            old_loss = loss        
            torch.save(rnn,'./model/lstm.pkl')

        '''
        '''
        plt.plot(training_target[:,time_len-1,:], color='r', linewidth=3.0)
        plt.plot(test_total[:,time_len-1,:], color='k', linewidth=1.0)
        plt.show()
        '''
        '''
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        ax.plot3D(training_target[:,time_len-1,0], training_target[:,time_len-1,1],training_target[:,time_len-1,2], '-.k')
        ax.plot3D(test_total[:,time_len-1,0],test_total[:,time_len-1,1],test_total[:,time_len-1,2],'-b')
        plt.show()
        '''
        fig = plt.figure()
        for i in range(1, 9):
            ax = fig.add_subplot(810 + i)
            ax.plot(training_target[:, time_len - 1, i - 1], '-k')
            ax.plot(test_total[:, time_len - 1, i - 1], '-.b')
        plt.show()

        plt.plot(loss_arr, '-b')

        plt.show()
% Import the patched model directly
net = importNetworkFromONNX('rf_resnet_patched.onnx');

% Save it to the workspace
save('matlab_resnet.mat', 'net');
disp('Successfully compiled and saved matlab_resnet.mat!');
function class_idx = classify_mod_ext(rx_samples, current_snr)
persistent net;
if isempty(net)
    project_root = fileparts(fileparts(mfilename('fullpath')));
    loaded = load(fullfile(project_root, 'models', 'matlab_resnet.mat'), 'net');
    net = loaded.net;
end

N = 1050;
raw_tensor = zeros(3, 1, N);
raw_tensor(1, 1, :) = current_snr;
raw_tensor(2, 1, :) = real(rx_samples(1:N)).';
raw_tensor(3, 1, :) = imag(rx_samples(1:N)).';

tensor_input = dlarray(raw_tensor, 'CBT');
pred = predict(net, tensor_input, 'Acceleration', 'none');
[~, idx] = max(extractdata(pred));
class_idx = double(idx);
end
function class_idx = sim_resnet_amc(rx_syms)
persistent net;
if isempty(net)
    project_root = fileparts(fileparts(mfilename('fullpath')));
    loaded = load(fullfile(project_root, 'models', 'matlab_resnet.mat'), 'net');
    net = loaded.net;
end

% Clamp SNR to max training range (35 dB)
snr = min(max(round(evalin('base', 'test_snr') / 5) * 5, -10), 35);N = 1050;
num_windows = 15; % 15 * 1050 = 15,750 symbols (fits inside 16,384 active 256-QAM symbols)
avg_probs = zeros(8, 1);

% Average softmax probabilities across 15 windows after the 10-symbol RRC delay
for w = 0:(num_windows - 1)
    idx_start = 11 + w * N;
    seg = rx_syms(idx_start : idx_start + N - 1);

    raw_tensor = zeros(3, 1, N);
    raw_tensor(1, 1, :) = snr;
    raw_tensor(2, 1, :) = real(seg).';
    raw_tensor(3, 1, :) = imag(seg).';

    pred = extractdata(predict(net, dlarray(raw_tensor, 'CBT'), 'Acceleration', 'none'));
    avg_probs = avg_probs + double(pred(:));
end

[~, idx] = max(avg_probs);
class_idx = complex(double(idx), 0);
assignin('base', 'last_rx_syms', rx_syms);
assignin('base', 'last_class_idx', idx);
end
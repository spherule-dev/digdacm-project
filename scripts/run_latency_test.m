clear;
clc;

fprintf('=== INFERENCE LATENCY ANALYSIS ===\n');

project_root = fileparts(fileparts(mfilename('fullpath')));
mat_path     = fullfile(project_root, 'models', 'matlab_resnet.mat');
test_dir     = fullfile(project_root, 'dataset', 'test');

if ~exist(mat_path, 'file')
    error('matlab_resnet.mat not found in models/! Run run_snr_sweep.m first.');
end
load(mat_path, 'net');
mod_names = {'psk_2', 'psk_4', 'psk_8', 'qam_128', 'qam_16', 'qam_256', 'qam_32', 'qam_64'};
target_snr = 20; % Grab sample data from a clean folder

% 1. Pre-load data into memory to prevent disk I/O from skewing the timing
fprintf('Loading sample data into RAM...\n');
tensor_inputs = {};

for m = 1:length(mod_names)
    snr_folder = fullfile(test_dir, mod_names{m}, sprintf('snr_%d', target_snr));
    if exist(snr_folder, 'dir')
        files = dir(fullfile(snr_folder, '*.csv'));
        % Grab a subset (e.g., 20 per class) to test 160 total samples
        for f = 1:min(20, length(files)) 
            data = readmatrix(fullfile(snr_folder, files(f).name));

            % Robust orientation validation
            if size(data, 2) ~= 3
                if size(data, 1) == 3
                    data = data'; 
                elseif numel(data) > 0 && mod(numel(data), 3) == 0
                    data = reshape(data, [], 3); 
                else
                    continue;
                end
            end

            actual_snr = data(1, 1); 
            iq_signal = data(:, 2:3); 
            N = size(iq_signal, 1);

            if N < 1050
                continue;
            end

            raw_tensor = zeros(3, 1, N);
            raw_tensor(1, 1, :) = actual_snr;
            raw_tensor(2, 1, :) = iq_signal(:, 1)';        
            raw_tensor(3, 1, :) = iq_signal(:, 2)';        

            tensor_inputs{end+1} = dlarray(raw_tensor, 'CBT');
        end
    end
end

num_samples = length(tensor_inputs);
if num_samples == 0
    error('No valid data found to test latency.');
end

% 2. Warm-up Phase (Forces MATLAB to compile the underlying C++/CUDA graph)
fprintf('Performing warm-up runs...\n');
for i = 1:5
    predict(net, tensor_inputs{1}, 'Acceleration', 'none');
end

% 3. Timed Inference Loop
fprintf('Timing raw inference across %d samples...\n', num_samples);
latencies = zeros(1, num_samples);

for i = 1:num_samples
    input_data = tensor_inputs{i};

    tic;
    predict(net, input_data, 'Acceleration', 'none');
    latencies(i) = toc;
end

% 4. Calculate and Report Results
mean_latency_ms = mean(latencies) * 1000;
median_latency_ms = median(latencies) * 1000;
std_latency_ms = std(latencies) * 1000;
throughput = round(1 / (mean_latency_ms / 1000));

fprintf('\n========================================\n');
fprintf('===      LATENCY TEST RESULTS        ===\n');
fprintf('========================================\n');
fprintf('Total Samples Tested : %d\n', num_samples);
fprintf('Mean Inference Time  : %.2f ms / sample\n', mean_latency_ms);
fprintf('Median Inference Time: %.2f ms / sample\n', median_latency_ms);
fprintf('Latency Std. Dev.    : %.2f ms\n', std_latency_ms);
fprintf('Estimated Throughput : %d samples / second\n', throughput);
fprintf('========================================\n');
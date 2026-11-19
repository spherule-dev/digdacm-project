clear;
clc;

fprintf('=== INITIALIZING SNR PARAMETER SWEEP ===\n');

project_root  = fileparts(fileparts(mfilename('fullpath')));
onnx_filename = fullfile(project_root, 'models', 'rf_resnet_patched.onnx');
mat_filename  = fullfile(project_root, 'models', 'matlab_resnet.mat');
test_dir      = fullfile(project_root, 'dataset', 'test');
out_dir       = fullfile(project_root, 'results');
if ~exist(out_dir, 'dir'), mkdir(out_dir); end

% 1. Cleanly load the network 
if exist(onnx_filename, 'file')
    fprintf('Importing network from %s...\n', onnx_filename);
    net = importNetworkFromONNX(onnx_filename);
    save(mat_filename, 'net');
elseif exist(mat_filename, 'file')
    fprintf('Loading saved network...\n');
    load(mat_filename, 'net');
else
    error('Could not find %s or %s!', onnx_filename, mat_filename);
end
mod_names = {'psk_2', 'psk_4', 'psk_8', 'qam_128', 'qam_16', 'qam_256', 'qam_32', 'qam_64'};
snr_range = -10:5:35; 

total_correct_high_snr = 0;
total_samples_high_snr = 0;

% Array to store accuracy values for the plot
accuracy_results = zeros(1, length(snr_range)); 

fprintf('\nRunning evaluation sweep across SNR range [-10 to 35 dB]...\n\n');

% 3. Main Evaluation Loops
for s = 1:length(snr_range)
    current_snr = snr_range(s);
    correct_count = 0;
    sample_count = 0;
    
    for m = 1:length(mod_names)
        mod_name = mod_names{m};
        snr_folder = fullfile(test_dir, mod_name, sprintf('snr_%d', current_snr));
        
        if ~exist(snr_folder, 'dir')
            continue; 
        end
        
        files = dir(fullfile(snr_folder, '*.csv'));
        
        for f = 1:length(files)
            file_path = fullfile(snr_folder, files(f).name);
            data = readmatrix(file_path);
            
            % Robust orientation & shape validation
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
            
            % Tensor construction
            raw_tensor = zeros(3, 1, N);
            raw_tensor(1, 1, :) = actual_snr;
            raw_tensor(2, 1, :) = iq_signal(:, 1)';        
            raw_tensor(3, 1, :) = iq_signal(:, 2)';        
            
            tensor_input = dlarray(raw_tensor, 'CBT');
            
            % Perform prediction
            preds = predict(net, tensor_input, 'Acceleration', 'none');
            
            [~, pred_idx] = max(extractdata(preds));
            
            if pred_idx == m
                correct_count = correct_count + 1;
            end
            sample_count = sample_count + 1;
        end
    end
    
    if sample_count > 0
        acc = (correct_count / sample_count) * 100;
        accuracy_results(s) = acc; % Store for plotting
        fprintf('SNR %2d dB -> Accuracy: %6.2f%% (%4d / %4d correct)\n', current_snr, acc, correct_count, sample_count);
    else
        accuracy_results(s) = NaN; % Handle missing data gracefully on the plot
        fprintf('SNR %2d dB -> No data found.\n', current_snr);
    end
    
    if current_snr >= 5
        total_correct_high_snr = total_correct_high_snr + correct_count;
        total_samples_high_snr = total_samples_high_snr + sample_count;
    end
end

% 4. Final Summary Results
if total_samples_high_snr > 0
    target_acc = (total_correct_high_snr / total_samples_high_snr) * 100;
    fprintf('\n========================================\n');
    fprintf('===       FINAL SWEEP RESULTS        ===\n');
    fprintf('========================================\n');
    fprintf('Target Accuracy (SNR >= 5dB): %.2f%%\n', target_acc);
    if target_acc >= 90.0
        fprintf('STATUS: SUCCESS! Target threshold (>90%%) achieved.\n');
    else
        fprintf('STATUS: Below 90%% target threshold.\n');
    end
    fprintf('========================================\n');
end

% 5. Generate and Save Plot
fprintf('\nGenerating and saving SNR vs Accuracy plot...\n');
fig = figure('Name', 'SNR vs Accuracy', 'Color', 'w', 'Position', [100, 100, 800, 600]);

% Plot the main accuracy curve
plot(snr_range, accuracy_results, '-o', 'LineWidth', 2.5, ...
    'MarkerSize', 8, 'MarkerFaceColor', [0 0.4470 0.7410], ...
    'Color', [0 0.4470 0.7410]);
hold on;

% Add the 90% target threshold line
yline(90, '--r', '90% Target Threshold', ...
    'LineWidth', 1.5, 'LabelHorizontalAlignment', 'left', ...
    'FontSize', 11, 'FontWeight', 'bold');

% Formatting for publication quality
grid on;
set(gca, 'FontSize', 12, 'GridAlpha', 0.3);
xlabel('Signal-to-Noise Ratio (dB)', 'FontSize', 14, 'FontWeight', 'bold');
ylabel('Classification Accuracy (%)', 'FontSize', 14, 'FontWeight', 'bold');
title('ResNet Modulation Classification Accuracy vs. SNR', 'FontSize', 16, 'FontWeight', 'bold');
ylim([0 105]);
xlim([min(snr_range)-1 max(snr_range)+1]);
xticks(snr_range);

% Save the figure in high resolution
out_file = fullfile(out_dir, 'SNR_Accuracy_Curve.png');
exportgraphics(fig, out_file, 'Resolution', 300);
fprintf('Plot saved successfully as "%s".\n', out_file);
clear;
clc;
close all;

fprintf('=== GENERATING PUBLICATION CONFUSION MATRICES ===\n');

project_root = fileparts(fileparts(mfilename('fullpath')));
mat_path     = fullfile(project_root, 'models', 'matlab_resnet.mat');
test_dir     = fullfile(project_root, 'dataset', 'test');
out_dir      = fullfile(project_root, 'results', 'confusion_matrices');
if ~exist(out_dir, 'dir'), mkdir(out_dir); end

if ~exist(mat_path, 'file')
    error('matlab_resnet.mat not found in models/! Run run_snr_sweep.m first.');
end
load(mat_path, 'net');

% Original folder names
mod_names = {'psk_2', 'psk_4', 'psk_8', 'qam_128', 'qam_16', 'qam_256', 'qam_32', 'qam_64'};
% Clean display names for the axes
display_names = {'PSK-2', 'PSK-4', 'PSK-8', 'QAM-16', 'QAM-32', 'QAM-64', 'QAM-128', 'QAM-256'}; 

% Evaluate at Low, Threshold, and High SNR
target_snrs = [-10, -5, 0, 5, 10, 15, 20, 25, 30, 35]; 

for s = 1:length(target_snrs)
    current_snr = target_snrs(s);
    fprintf('Evaluating SNR: %2d dB... ', current_snr);
    
    true_labels = categorical.empty;
    pred_labels = categorical.empty;
    
    for m = 1:length(mod_names)
        mod_name = mod_names{m};
        
        % Map folder name to the clean display name
        actual_class_name = strrep(upper(mod_name), '_', '-'); 
        
        snr_folder = fullfile(test_dir, mod_name, sprintf('snr_%d', current_snr));
        if ~exist(snr_folder, 'dir')
            continue; 
        end
        
        files = dir(fullfile(snr_folder, '*.csv'));
        
        for f = 1:length(files)
            file_path = fullfile(snr_folder, files(f).name);
            data = readmatrix(file_path);
            
            % Robust orientation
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
            
            % Tensor construction [3, 1, N]
            raw_tensor = zeros(3, 1, N);
            raw_tensor(1, 1, :) = actual_snr;
            raw_tensor(2, 1, :) = iq_signal(:, 1)';        
            raw_tensor(3, 1, :) = iq_signal(:, 2)';        
            
            tensor_input = dlarray(raw_tensor, 'CBT');
            
            % Predict with downsample bug bypass
            preds = predict(net, tensor_input, 'Acceleration', 'none');
            [~, pred_idx] = max(extractdata(preds));
            
            % Map predicted index back to clean string label
            predicted_class_name = strrep(upper(mod_names{pred_idx}), '_', '-');
            
            % Append to categorical arrays
            true_labels(end+1) = categorical({actual_class_name});
            pred_labels(end+1) = categorical({predicted_class_name});
        end
    end
    
    if ~isempty(true_labels)
        % Create the figure
        fig = figure('Name', sprintf('Confusion Matrix %d dB', current_snr), ...
            'Color', 'w', 'Position', [100+(s*50), 100+(s*50), 800, 650]);
        
        % Generate the confusion chart
        cm = confusionchart(true_labels, pred_labels, ...
            'Title', sprintf('Modulation Confusion Matrix at %d dB SNR', current_snr), ...
            'ColumnSummary', 'column-normalized', ...
            'RowSummary', 'row-normalized');
        
        % Force a logical, consistent axis order (Phase -> Low QAM -> High QAM)
        sortClasses(cm, display_names);
        
        % Publication formatting tweaks
        cm.FontSize = 13;
        cm.DiagonalColor = [0 0.4470 0.7410]; % Classic MATLAB Blue
        
        % Export high-res PNG
        filename = fullfile(out_dir, sprintf('Confusion_Matrix_%ddB.png', current_snr));
        exportgraphics(fig, filename, 'Resolution', 300);
        fprintf('Saved %s\n', filename);
    else
        fprintf('No data found.\n');
    end
end

fprintf('\n=== MATRICES GENERATED SUCCESSFULLY ===\n');
% Add all project folders to MATLAB path
addpath(genpath(pwd));

% Route Simulink cache (.slxc, slprj) into a dedicated folder
cache_dir = fullfile(pwd, 'simulink', 'cache');
if ~exist(cache_dir, 'dir'), mkdir(cache_dir); end
Simulink.fileGenControl('set', 'CacheFolder', cache_dir, 'CodeGenFolder', cache_dir);

% Always resolves to ~/projects/digdacm-project/ regardless of current folder
script_dir   = fileparts(mfilename('fullpath'));
project_root = fileparts(script_dir);
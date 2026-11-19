classdef SliceLayer1000 < nnet.layer.Layer & nnet.layer.Formattable
    % A custom layer auto-generated while importing an ONNX network.
    %#codegen

    %#ok<*PROPLC>
    %#ok<*NBRAK>
    %#ok<*INUSL>
    %#ok<*VARARG>
    properties (Learnable)
    end

    properties (State)
    end

    properties
        Vars
        NumDims
    end

    methods(Static, Hidden)
        % Specify the properties of the class that will not be modified
        % after the first assignment.
        function p = matlabCodegenNontunableProperties(~)
            p = {
                % Constants, i.e., Vars, NumDims and all learnables and states
                'Vars'
                'NumDims'
                };
        end
    end


    methods(Static, Hidden)
        % Instantiate a codegenable layer instance from a MATLAB layer instance
        function this_cg = matlabCodegenToRedirected(mlInstance)
            this_cg = rf_resnet_patched.coder.SliceLayer1000(mlInstance);
        end
        function this_ml = matlabCodegenFromRedirected(cgInstance)
            this_ml = rf_resnet_patched.SliceLayer1000(cgInstance.Name);
            if isstruct(cgInstance.Vars)
                names = fieldnames(cgInstance.Vars);
                for i=1:numel(names)
                    fieldname = names{i};
                    this_ml.Vars.(fieldname) = dlarray(cgInstance.Vars.(fieldname));
                end
            else
                this_ml.Vars = [];
            end
            this_ml.NumDims = cgInstance.NumDims;
        end
    end

    methods
        function this = SliceLayer1000(mlInstance)
            this.Name = mlInstance.Name;
            this.OutputNames = {'slice_1'};
            if isstruct(mlInstance.Vars)
                names = fieldnames(mlInstance.Vars);
                for i=1:numel(names)
                    fieldname = names{i};
                    this.Vars.(fieldname) = rf_resnet_patched.coder.ops.extractIfDlarray(mlInstance.Vars.(fieldname));
                end
            else
                this.Vars = [];
            end

            this.NumDims = mlInstance.NumDims;
        end

        function [slice_1] = predict(this, rf_signal__)
            if isdlarray(rf_signal__)
                rf_signal_ = stripdims(rf_signal__);
            else
                rf_signal_ = rf_signal__;
            end
            rf_signalNumDims = 3;
            rf_signal = rf_resnet_patched.coder.ops.permuteInputVar(rf_signal_, [2 1 3], 3);

            [slice_1__, slice_1NumDims__] = SliceGraph1000(this, rf_signal, rf_signalNumDims, false);
            slice_1_ = rf_resnet_patched.coder.ops.permuteOutputVar(slice_1__, [2 1 3], 3);

            slice_1 = dlarray(single(slice_1_), 'CBT');
        end

        function [slice_1, slice_1NumDims1001] = SliceGraph1000(this, rf_signal, rf_signalNumDims, Training)

            % Execute the operators:
            % Slice:
            [indices1000, slice_1NumDims] = rf_resnet_patched.coder.ops.prepareSliceArgs(rf_signal, this.Vars.val_6, this.Vars.val_10, this.Vars.val_6, this.Vars.val_6, coder.const(rf_signalNumDims));
            slice_1 = rf_signal(indices1000{:});

            % Set graph output arguments
            slice_1NumDims1001 = coder.const(slice_1NumDims);

        end

    end

end
#include "Cuda/Executor/Stages.h"

#include <limits>

#include "Cuda/Scan/PrintDevelop.h"

namespace JuicerCuda {

    static JuicerCuda::EnlargerPrintLinearExposurePlanes
    enlarger_print_linear_planes(
        const JuicerCuda::Diffusion::StagePlaneSet& planes) noexcept {
        return {
            planes.redSensitive,
            planes.greenSensitive,
            planes.blueSensitive,
            planes.rowStrideFloats};
    }

    static void develop_print_medium(
        JuicerCuda::PrintPipelineRunParams& run,
        JuicerProcess::Root::PreparedCudaFrame& preparedFrame,
        DiffusionStageBinding& printEnlargerDiffusion,
        const ScheduleInput& input,
        const OpticalWorkspace& optical,
        const ExecutionErrors& errors) {
        cudaError_t launchError = cudaSuccess;
        const auto& frame = input.frame;
        void* stream = frame.stream;

        if (frame.diffusionFrameSet && frame.diffusionFrameSet->enlarger) {
            if (!printEnlargerDiffusion.active) {
                errors.fail_route(
                    "MissingRequiredResource component=diffusion field=enlarger_stage_binding");
            }
            const auto& layout = printEnlargerDiffusion.layout;
            const double sampleCount = static_cast<double>(layout.width) * layout.height;
            // Reflection preserves a sample bound B. The unscaled forward
            // FFT is bounded by N*B and the normalized PSF has unit L1 norm.
            // The complex multiply sums two products before dividing by N.
            // The unscaled inverse can grow by N again. Leave headroom over
            // 2*N*B for complex intermediates and transform rounding.
            constexpr double kTransformHeadroom = 16.0;
            const double limit = std::numeric_limits<float>::max() /
                                 (kTransformHeadroom * sampleCount);
            EnlargerExposureRangeCheck rangeCheck;
            if (input.preparation.enlargerExposureAbsBound > limit) {
                if (!run.scanStage.scanErrorFlag) {
                    errors.fail_route("MissingRequiredResource component=diffusion field=exposure_range_flag");
                }
                rangeCheck = {static_cast<float>(limit), run.scanStage.scanErrorFlag};
            }

            preparedFrame.mark_diffusion_work_enqueued();
            JuicerCuda::EnlargerPrintLinearExposurePlanes
                printEnlargerLinear = enlarger_print_linear_planes(
                    printEnlargerDiffusion.stagePlanes);
            launchError =
                juicer_cuda_print_focused_enlarger_linear_exposure(
                    &run,
                    optical.density.c,
                    optical.density.m,
                    optical.density.y,
                    printEnlargerLinear,
                    optical.scanner.filmDustTransmittance,
                    rangeCheck,
                    stream);
            if (launchError != cudaSuccess) {
                errors.fail_stage(
                    "print_enlarger_linear_exposure_launch",
                    "print enlarger-linear exposure launch failed",
                    launchError);
            }

            if (rangeCheck.frameFlags) {
                int flags = 0;
                Failure failure;
                if (!preparedFrame.read_scan_error_flags(stream, flags, failure)) {
                    errors.fail_submission("print_enlarger_exposure_range", "enlarger diffusion input validation failed", failure, ExecutionErrors::SubmissionDiagnostic::OperationAndProducer);
                }
                if ((flags & kEnlargerExposureRangeError) != 0) {
                    errors.fail_route("enlarger diffusion exceeds the Float32 transform range");
                }
            }

            JuicerCuda::Diffusion::StageLaunchRequest
                diffusionLaunch{};
            diffusionLaunch.layout = printEnlargerDiffusion.layout;
            diffusionLaunch.geometry =
                printEnlargerDiffusion.geometry;
            diffusionLaunch.fullFrame =
                printEnlargerDiffusion.fullFrame;
            diffusionLaunch.spectra = printEnlargerDiffusion.spectra;
            diffusionLaunch.execution =
                printEnlargerDiffusion.execution;
            diffusionLaunch.planes =
                &printEnlargerDiffusion.stagePlanes;
            diffusionLaunch.stream =
                reinterpret_cast<cudaStream_t>(stream);
            check_diffusion_launch(Diffusion::launch_stage(diffusionLaunch), "print enlarger diffusion launch failed", errors);
            // launch_stage rotates semantic plane pointers after each channel.
            printEnlargerLinear = enlarger_print_linear_planes(
                printEnlargerDiffusion.stagePlanes);
            launchError =
                juicer_cuda_print_focused_develop_from_enlarger_linear(
                    &run,
                    printEnlargerLinear,
                    optical.density.c,
                    optical.density.m,
                    optical.density.y,
                    stream);
            if (launchError != cudaSuccess) {
                errors.fail_stage(
                    "print_develop_from_enlarger_linear_launch",
                    "print development from enlarger-linear exposure failed",
                    launchError);
            }
        } else {
            launchError =
                juicer_cuda_print_focused_continue_from_capture_density(
                    &run,
                    optical.density.c,
                    optical.density.m,
                    optical.density.y,
                    optical.scanner.filmDustTransmittance,
                    stream);
            if (launchError != cudaSuccess) {
                errors.fail_stage(
                    "print_continuation_from_capture_density_launch",
                    "print continuation from capture density launch failed",
                    launchError);
            }
        }
    }

    void execute_print_schedule(JuicerProcess::Root& root, const ScheduleInput& input, PendingContextLossRecovery& recovery, FjAbortCallback abortCallback) {
        const auto& frame = input.frame;
        const bool cameraAutoEnabled = input.cameraAutoEnabled;
        const auto cameraMeteringMethod = input.meteringMethod;
        const auto& descriptors = input.descriptors;
        const ExecutionErrors errors{recovery, frame.traceInfo, "CUDA print route blocked"};
        const GrainModel grainModel = grain_model(input);
        const bool grainDebugActive =
            descriptors.grain.has_value() && input.grain.coefficients.debugView != 0;
        const bool filmEffectsActive =
            descriptors.effects.has_value() &&
            descriptors.effects->filmActive;
        const bool gateOutputActive =
            descriptors.effects.has_value() &&
            descriptors.effects->gateOutputActive;
        const bool cameraDiffusionActive =
            frame.diffusionFrameSet.has_value() &&
            frame.diffusionFrameSet->camera.has_value();
        const bool enlargerDiffusionActive =
            frame.diffusionFrameSet.has_value() &&
            frame.diffusionFrameSet->enlarger.has_value();
        const bool routeDiffusionActive =
            cameraDiffusionActive || enlargerDiffusionActive;
        const bool captureDensityConsumerActive =
            grainModel != GrainModel::Disabled || filmEffectsActive;
        auto preparedFrame = prepare_capture_frame(root, input, abortCallback, errors);
        const auto& snapshot = preparedFrame.admitted_snapshot();

        JuicerCuda::ScatterHalationPreparedView printHalation =
            preparedFrame.scatter_halation_resources();
        const bool halationExecutable = printHalation.descriptor != nullptr;
        const bool boostExecutable = input.identity.highlightBoostHash != 0;
        const bool cameraFilmLinearActive =
            cameraDiffusionActive || halationExecutable || boostExecutable;
        DiffusionStageBinding printCameraDiffusion{};
        DiffusionStageBinding printEnlargerDiffusion{};
        bind_diffusion(preparedFrame, frame, printCameraDiffusion, &printEnlargerDiffusion, errors);
        const JuicerProcess::Root::PreparedCudaFrame::FocusedPreparedView prepared =
            preparedFrame.focused_resources();
        const JuicerProcess::Root::PreparedCudaFrame::PrintPreparedView preparedPrint =
            preparedFrame.print_resources();
        if (!prepared.active || !preparedPrint.active ||
            prepared.selectedMethod != input.film.method) {
            errors.fail_route(
                "The prepared CUDA resources do not match the Print scan.");
        }
        const auto scannerCorrection = input.correction;
        JuicerCuda::PrintPipelineRunParams run{};
        bind_run_images(run, frame);

        JuicerCuda::FilmPayloadPack filmPayloads{};
        std::string payloadDiagnostic;
        if (!JuicerCuda::pack_film_payloads(
                input.film,
                prepared.film,
                nullptr,
                input.filmRouteCorrectionScale,
                filmPayloads,
                payloadDiagnostic)) {
            errors.fail_route(payloadDiagnostic.c_str());
        }

        if (cameraAutoEnabled) {
            meter_camera_exposure(
                preparedFrame,
                filmPayloads,
                frame,
                cameraMeteringMethod,
                "CUDA is missing the Print scan auto exposure buffers.",
                errors);
        }

        JuicerCuda::PrintCudaPayloadPack printPayloads{};
        if (!JuicerCuda::pack_print_cuda_payloads(
                input.printExposure,
                input.preflashExposure,
                preparedPrint,
                scannerCorrection.exposureScale,
                printPayloads,
                payloadDiagnostic)) {
            errors.fail_route(payloadDiagnostic.c_str());
        }
        bind_run_film(run, filmPayloads);
        run.printExpose = printPayloads.expose;
        run.printDevelop = printPayloads.develop;
        auto printCameraFilmLinear = expose_camera(CaptureRoute::Print, run, preparedFrame, input.identity, frame, snapshot, cameraDiffusionActive, printCameraDiffusion, printHalation, errors);
        const auto execution = select_capture_execution(routeDiffusionActive || halationExecutable, descriptors, captureDensityConsumerActive, gateOutputActive);
        using ResourceManager::DirWorkspaceReuse;
        auto reuse = DirWorkspaceReuse::None;
        if (execution == CaptureExecution::MaterializedDensity &&
            input.identity.capturePolarity == Spektrafilm::ProfilePolarity::Negative) {
            const bool allowCarrier = halationExecutable && !routeDiffusionActive && !boostExecutable &&
                                      !grainDebugActive && !filmEffectsActive && !gateOutputActive;
            if (grainModel == GrainModel::GrainV2) {
                reuse = allowCarrier ? DirWorkspaceReuse::GlareBlurAndHalationCarrier : DirWorkspaceReuse::GlareBlur;
            } else if (grainModel == GrainModel::Disabled && allowCarrier) {
                reuse = DirWorkspaceReuse::LargeFrameCombinedOnly;
            }
        }
        auto focusedWorkspace = prepare_capture_workspace(CaptureRoute::Print, reuse, preparedFrame, input, errors);
        std::optional<DirBuildResult> dirBuild;
        const EffectsPayloads effects = pack_effects_payloads(preparedFrame, descriptors.effects, errors);
        OpticalWorkspace optical;
        if (execution != CaptureExecution::Monolithic) {
            optical = bind_optical_workspace(CaptureRoute::Print, preparedFrame, focusedWorkspace, frame.stream, descriptors.effects, errors);
        }
        const auto grain = bind_capture_grain(CaptureRoute::Print, grainModel, preparedFrame, focusedWorkspace, input, errors);
        pack_scan_stage(run.scanStage, prepared, input.outputGamut, scannerCorrection, errors);
        bind_scan_error_readback(CaptureRoute::Print, preparedFrame, run.scanStage, frame.stream, errors);
        if (descriptors.dir.hash != 0) {
            dirBuild = build_spatial_dir(CaptureRoute::Print, run, preparedFrame, focusedWorkspace, descriptors.dir, printCameraFilmLinear, cameraFilmLinearActive, frame.stream, execution, errors);
        }
        const ScannerInput scannerInput = [&]() -> ScannerInput {
            if (execution == CaptureExecution::Monolithic) {
                return MonolithicScan{printCameraFilmLinear};
            }
            if (execution == CaptureExecution::FusedDirScanner) {
                return FusedDirScanner{printCameraFilmLinear};
            }
            develop_capture(CaptureRoute::Print, run, printCameraFilmLinear, cameraFilmLinearActive, dirBuild, descriptors.dir, optical, grainModel, grain, filmEffectsActive, effects, grainDebugActive, frame.stream, errors);
            if (!grainDebugActive) {
                if (!routeDiffusionActive && run.printExpose.active) {
                    return CaptureDensityForPrint{optical.density};
                }
                develop_print_medium(run, preparedFrame, printEnlargerDiffusion, input, optical, errors);
            }
            return MaterializedDensity{optical.density};
        }();
        if (routeDiffusionActive) {
            JuicerCuda::Failure diffusionReleaseError;
            if (!preparedFrame.release_diffusion_resources_after_use(
                    frame.stream,
                    diffusionReleaseError)) {
                errors.fail_submission(
                    "print_diffusion_release_after_use",
                    "print diffusion resource release failed",
                    diffusionReleaseError);
            }
            printCameraDiffusion = {};
            printEnlargerDiffusion = {};
            printCameraFilmLinear = {};
        }

        if (gateOutputActive && !grainDebugActive && descriptors.effects->gateTransmittanceActive) {
            build_gate_mask(CaptureRoute::Print, effects, optical, frame.stream, errors);
        }
        scan_print_output(
            run,
            *prepared.scannerSpectra,
            preparedFrame,
            focusedWorkspace,
            descriptors,
            optical,
            effects,
            scannerInput,
            grainDebugActive,
            dirBuild,
            gateOutputActive,
            frame,
            input.glareHash,
            snapshot,
            errors);
        finish_scan_error_readback(CaptureRoute::Print, preparedFrame, run.scanStage, input.identity, printHalation, snapshot, frame.stream, errors);
        if (boostExecutable) {
            check_highlight_reconstruction(preparedFrame, input.identity, errors);
        }
        finish_frame(CaptureRoute::Print, preparedFrame, input.identity, printHalation, snapshot, frame.stream, abortCallback, errors);
    }

} // namespace JuicerCuda

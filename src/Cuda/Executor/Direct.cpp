#include "Cuda/Executor/Stages.h"


namespace JuicerCuda {

    void execute_direct_schedule(JuicerProcess::Root& root, const ScheduleInput& input, PendingContextLossRecovery& recovery, FjAbortCallback abortCallback) {
        const auto& frame = input.frame;
        const bool cameraAutoEnabled = input.cameraAutoEnabled;
        const auto cameraMeteringMethod = input.meteringMethod;
        const auto& descriptors = input.descriptors;
        const ExecutionErrors errors{recovery, frame.traceInfo, "CUDA direct route blocked"};
        const GrainModel grainModel = grain_model(input);
        const bool grainDebugActive =
            descriptors.grain.has_value() && input.grain.coefficients.debug_view != 0;
        const bool filmEffectsActive =
            descriptors.effects.has_value() &&
            descriptors.effects->filmActive;
        const bool gateOutputActive =
            descriptors.effects.has_value() &&
            descriptors.effects->gateOutputActive;
        const bool cameraDiffusionActive =
            frame.diffusionFrameSet.has_value() &&
            frame.diffusionFrameSet->camera.has_value();
        const bool captureDensityConsumerActive =
            grainModel != GrainModel::Disabled || filmEffectsActive;
        const auto scannerCorrection = input.correction;
        auto preparedFrame = prepare_capture_frame(root, input, abortCallback, errors);
        const auto& snapshot = preparedFrame.admitted_snapshot();

        JuicerCuda::ScatterHalationPreparedView directHalation =
            preparedFrame.scatter_halation_resources();
        const bool halationExecutable = directHalation.descriptor != nullptr;
        const bool boostExecutable = input.identity.highlightBoostHash != 0;
        const bool spatialOpticsActive = cameraDiffusionActive || halationExecutable;
        const bool cameraFilmLinearActive = spatialOpticsActive || boostExecutable;
        DiffusionStageBinding directCameraDiffusion{};
        bind_diffusion(preparedFrame, frame, directCameraDiffusion, nullptr, errors);
        const JuicerProcess::Root::PreparedCudaFrame::FocusedPreparedView prepared =
            preparedFrame.focused_resources();
        if (!prepared.active ||
            prepared.selectedMethod != input.film.method) {
            errors.fail_route("The prepared CUDA resources do not match the Direct scan.");
        }

        JuicerCuda::FilmScanRunParams run{};
        bind_run_images(run, frame);

        JuicerCuda::FilmPayloadPack directFilmPayloads{};
        std::string packDiagnostic;
        if (!JuicerCuda::pack_film_payloads(
                input.film,
                prepared.film,
                nullptr,
                input.filmRouteCorrectionScale,
                directFilmPayloads,
                packDiagnostic)) {
            errors.fail_route(packDiagnostic.c_str());
        }

        if (cameraAutoEnabled) {
            meter_camera_exposure(
                preparedFrame,
                directFilmPayloads,
                frame,
                cameraMeteringMethod,
                "CUDA is missing the Direct scan auto exposure buffers.",
                errors);
        }

        bind_run_film(run, directFilmPayloads);
        auto directCameraFilmLinear = expose_camera(CaptureRoute::Direct, run, preparedFrame, input.identity, frame, snapshot, cameraDiffusionActive, directCameraDiffusion, directHalation, errors);
        const auto execution = select_capture_execution(spatialOpticsActive, descriptors, captureDensityConsumerActive, gateOutputActive);
        auto focusedWorkspace = prepare_capture_workspace(CaptureRoute::Direct, ResourceManager::DirWorkspaceReuse::None, preparedFrame, input, errors);
        std::optional<DirBuildResult> dirBuild;
        const EffectsPayloads effects = pack_effects_payloads(preparedFrame, descriptors.effects, errors);
        OpticalWorkspace optical;
        if (execution != CaptureExecution::Monolithic) {
            optical = bind_optical_workspace(CaptureRoute::Direct, preparedFrame, focusedWorkspace, frame.stream, descriptors.effects, errors);
        }
        const auto grain = bind_capture_grain(CaptureRoute::Direct, grainModel, preparedFrame, focusedWorkspace, input, errors);
        if (descriptors.dir.hash != 0) {
            dirBuild = build_spatial_dir(CaptureRoute::Direct, run, preparedFrame, focusedWorkspace, descriptors.dir, directCameraFilmLinear, cameraFilmLinearActive, frame.stream, execution, errors);
        }
        pack_scan_stage(run.scanStage, prepared, input.outputGamut, scannerCorrection, errors);
        bind_scan_error_readback(CaptureRoute::Direct, preparedFrame, run.scanStage, frame.stream, errors);
        const ScannerInput scannerInput = [&]() -> ScannerInput {
            if (execution == CaptureExecution::Monolithic) {
                return MonolithicScan{directCameraFilmLinear};
            }
            if (execution == CaptureExecution::FusedDirScanner) {
                return FusedDirScanner{directCameraFilmLinear};
            }
            develop_capture(CaptureRoute::Direct, run, directCameraFilmLinear, cameraFilmLinearActive, dirBuild, descriptors.dir, optical, grainModel, grain, filmEffectsActive, effects, grainDebugActive, frame.stream, errors);
            return MaterializedDensity{optical.density};
        }();
        if (cameraDiffusionActive) {
            JuicerCuda::Failure diffusionReleaseError;
            if (!preparedFrame.release_diffusion_resources_after_use(
                    frame.stream,
                    diffusionReleaseError)) {
                errors.fail_submission(
                    "direct_diffusion_release_after_use",
                    "direct diffusion resource release failed",
                    diffusionReleaseError);
            }
            directCameraDiffusion = {};
            directCameraFilmLinear = {};
        }

        if (gateOutputActive && !grainDebugActive && descriptors.effects->gateTransmittanceActive) {
            build_gate_mask(CaptureRoute::Direct, effects, optical, frame.stream, errors);
        }
        scan_direct_output(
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
            errors);
        finish_scan_error_readback(CaptureRoute::Direct, preparedFrame, run.scanStage, input.identity, directHalation, snapshot, frame.stream, errors);
        if (boostExecutable) {
            check_highlight_reconstruction(preparedFrame, input.identity, errors);
        }
        finish_frame(CaptureRoute::Direct, preparedFrame, input.identity, directHalation, snapshot, frame.stream, abortCallback, errors);
    }


} // namespace JuicerCuda

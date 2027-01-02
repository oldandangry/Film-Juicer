#include "spectral_xyz.h"

#include "Cuda/Scan/JuicerCudaSpectralScan.cuh"
#include "Cuda/Scan/OutputEncoding.cuh"

namespace {
    __global__ void colour_sample(
        JuicerCuda::OutputEncodingPayload encoding,
        JuicerCuda::FilmRawPayload film,
        double3 sample,
        JuicerTests::ColourSample* output) {
        const float input[]{static_cast<float>(sample.x), static_cast<float>(sample.y), static_cast<float>(sample.z)};
        const auto tag = static_cast<unsigned int>(film.inputColorSpaceIndex);
        apply_input_cctf_decoding_device({tag, 1}, input, output->decoded);
        apply_input_cctf_decoding_device({tag, 0}, input, output->linear);
        convert_input_to_working_xyz_device(film, input, output->working);
        convert_input_to_sRGB_device(film, input, output->srgb);
        double rgb[]{sample.x, sample.y, sample.z};
        JuicerCuda::write_scan_rgb_device(encoding, rgb, output->output, &output->error);
    }

    __global__ void expose_chart(JuicerCuda::FilmScanRunParams params, JuicerTests::ExposureChart* chart) {
        const auto i = threadIdx.x;
        const auto* rgb = chart->rgb[i];
        reconstruct_film_raw_device(params.filmRaw, params.filmExpose.reconstruction, rgb, chart->raw[i]);
        compute_camera_film_linear_exposure_device(params, rgb, chart->manual[i]);
        params.filmExpose.exposureScaleDevice = &chart->meterScale;
        compute_camera_film_linear_exposure_device(params, rgb, chart->automatic[i]);
    }

    __global__ void spectral_sample(
        JuicerCuda::ScannerSpectra spectra,
        float cyan,
        float magenta,
        float yellow,
        JuicerTests::SpectralSample* output) {
        const float density[]{cyan, magenta, yellow};
        JuicerTests::SpectralSample result{};
        result.success = JuicerCuda::spectral_xyz(spectra, density, result.xyz);
        *output = result;
    }
} // namespace

namespace JuicerTests {
    cudaError_t launch_colour_sample(
        const JuicerCuda::OutputEncodingPayload& encoding,
        const JuicerCuda::FilmRawPayload& film,
        std::array<double, 3> rgb,
        ColourSample* output) {
        colour_sample<<<1, 1>>>(encoding, film, make_double3(rgb[0], rgb[1], rgb[2]), output);
        return cudaGetLastError();
    }

    cudaError_t launch_exposure_chart(
        JuicerCuda::FilmRawPayload film,
        JuicerCuda::FilmReconstructionPayload reconstruction,
        ExposureChart* chart) {
        JuicerCuda::FilmScanRunParams params{};
        params.filmRaw = film;
        params.filmExpose.reconstruction = reconstruction;
        params.filmExpose.manualExposureScale = 0.5F;
        expose_chart<<<1, ExposureChart::kPixels>>>(params, chart);
        return cudaGetLastError();
    }

    cudaError_t launch_spectral_sample(
        const JuicerCuda::ScannerSpectra& spectra,
        std::array<float, 3> density,
        SpectralSample* output,
        cudaStream_t stream) {
        spectral_sample<<<1, 1, 0, stream>>>(spectra, density[0], density[1], density[2], output);
        return cudaGetLastError();
    }
} // namespace JuicerTests

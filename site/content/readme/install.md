- **Windows 10/11 x64**: close Resolve, run [**{{windows_asset}}**]({{windows_url}}), then find **Juicer** under **OpenFX → Negative-juice**.
- **x86-64 Linux**: the [**{{linux_asset}}**]({{linux_url}}) bundle needs glibc {{glibc}} or newer and the NVIDIA driver's `libcuda.so.1`. Resolve on Linux has been reported working on Arch/CachyOS; other distributions are not yet broadly validated. Close Resolve. When updating, first move the old `juicer.ofx.bundle` out of the OFX search directories, because copying over it keeps files the new release no longer ships. Copy the whole bundle, keeping `Contents/Resources` and `Contents/Legal`:

  ```sh
  tar -xzf {{linux_asset}}
  sudo mkdir -p /usr/OFX/Plugins/
  sudo cp -a juicer.ofx.bundle /usr/OFX/Plugins/
  ```

- Rendering needs Resolve set up for CUDA processing, an NVIDIA {{gpu}} GPU or newer and a driver supporting CUDA {{cuda}}. There is no CPU, OpenCL or Metal path. The packages include the CUDA runtime, so you need no CUDA Toolkit, Python or spektrafilm.

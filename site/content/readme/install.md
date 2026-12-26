[Film-Juicer {{version}}]({{release_url}}) needs an NVIDIA {{gpu}} GPU or newer, a driver supporting CUDA {{cuda}} and Resolve set to CUDA processing. There is no CPU, OpenCL or Metal path. Both packages include the CUDA runtime. You don't need the CUDA Toolkit, Python or spektrafilm.

### Windows 10/11 x64

Close Resolve and run [**{{windows_asset}}**]({{windows_url}}). Reopen Resolve and look for **Juicer** under **OpenFX → Negative-juice**.

### Linux x86-64

Download [**{{linux_asset}}**]({{linux_url}}). The bundle needs glibc {{glibc}} or newer and the NVIDIA driver's `libcuda.so.1`. Resolve on Linux has been reported working on Arch/CachyOS. Other distributions are not yet broadly validated.

Close Resolve. When updating, first move the old `juicer.ofx.bundle` out of the OFX search directories. Copying over it leaves files the new release no longer ships.

Copy the whole bundle, including `Contents/Resources` and `Contents/Legal`.

```sh
tar -xzf {{linux_asset}}
sudo mkdir -p /usr/OFX/Plugins/
sudo cp -a juicer.ofx.bundle /usr/OFX/Plugins/
```

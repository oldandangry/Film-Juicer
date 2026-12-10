+++
title = "Install and first grade"
lede = "Install the plug-in on Windows or Linux, then make a first grade with a shot you know well."
+++

Film-Juicer is an OpenFX plug-in for DaVinci Resolve on Windows and x86-64 Linux. Rendering is done by NVIDIA CUDA.

## Requirements

- Windows 10/11 x64 or x86-64 Linux.
- DaVinci Resolve configured for CUDA GPU processing.
- An NVIDIA {{gpu}} GPU or newer (compute capability {{compute_capability}} or higher), with a driver that supports CUDA {{cuda}}.

The release packages include the CUDA runtime components the plug-in needs. You do not need to install the CUDA Toolkit, Python or spektrafilm.

```warning
title = "GPU"
observation = "Rendering requires CUDA. There is no CPU, OpenCL or Metal render path."
action = "Set DaVinci Resolve to CUDA GPU processing before you add **Juicer** to a node."
```

## Windows

1. Download [**{{windows_asset}}**]({{windows_url}}).
2. Close Resolve and run the installer.
3. Restart Resolve and find **Juicer** under **OpenFX → Negative-juice**.

## Linux

Download [**{{linux_asset}}**]({{linux_url}}). Choose the bundle under **Assets** on the [release page]({{release_url}}), not GitHub's source-code archives.

The v{{version}} bundle requires **glibc {{glibc}} or newer**, including the system C math library and the x86-64 dynamic loader, plus the NVIDIA driver's `libcuda.so.1`. CUDA, cuFFT and the GNU C++ support runtime are linked statically into the plug-in, so Film-Juicer needs no separate CUDA or C++ runtime package. Resolve still needs its own system dependencies.

Use a current NVIDIA driver compatible with CUDA {{cuda}}. NVIDIA lists **{{linux_driver}}** as the corresponding Linux driver baseline in its [CUDA {{cuda}} release notes]({{cuda_notes}}). That is a recommendation, not a minimum tested for Film-Juicer.

Resolve on Linux has been reported working on Arch/CachyOS; other distributions are not yet broadly validated. Meeting the glibc requirement alone does not establish Resolve compatibility.

Close Resolve. When updating, first move the old `juicer.ofx.bundle` out of the OFX search directories: copying over it keeps files the new release no longer ships. Then, in a terminal opened in the folder that holds the download, run:

```sh
tar -xzf {{linux_asset}}
sudo mkdir -p /usr/OFX/Plugins/
sudo cp -a juicer.ofx.bundle /usr/OFX/Plugins/
```

Copy the whole bundle, keeping `Contents/Resources` and `Contents/Legal`. The installed binary is then at:

```text
/usr/OFX/Plugins/juicer.ofx.bundle/Contents/Linux-x86-64/juicer.ofx
```

Restart Resolve and find **Juicer** under **OpenFX → Negative-juice**.

### If the plug-in does not appear

Check the driver and system libraries:

```sh
nvidia-smi
getconf GNU_LIBC_VERSION
ldd /usr/OFX/Plugins/juicer.ofx.bundle/Contents/Linux-x86-64/juicer.ofx
```

Look for missing libraries or a `GLIBC_… not found` message, and confirm that Resolve is using CUDA. The driver library is loaded at runtime, so it does not appear in the `ldd` listing. A system with glibc older than {{glibc}} needs a compatible build or a newer distribution to use this bundle.

## First grade

Start with a shot whose exposure and colour you know reasonably well. A familiar face and a few highlights tell you more than an image already carrying six creative transforms.

1. Prepare a scene-linear signal and set **Input color space** to match its primaries. Leave **Decode input CCTF** off when the input is already linear. [Colour management](colour.html#colour-management) lists the supported encodings.
2. Select a **Film stock** and a **Scan route**. The defaults are {{film_default}} and Negative print scan, printing onto {{print_default}}.
3. Set capture exposure with **Exposure Compensation Ev**. **Camera auto exposure** is on by default; turn it off to set exposure by hand, without the meter responding to changes in the image.
4. On a print route, choose **Print paper**, then adjust **Print exposure** and the enlarger Y/M/C offsets to balance the print.
5. Set **Output color space** and **Apply output CCTF** for the signal your next node expects. The default output is encoded sRGB, so change it if you return to a different working space.
6. Once colour and tone are in place, set the film format and refine grain, diffusion, halation and scanner finishing.

Get stock, exposure, route and colour management right first. Adding dirt to a colour-management problem gives you a dirty colour-management problem. The dust has done its job; the rest is still up to you.

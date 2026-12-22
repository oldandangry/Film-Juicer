+++
title = "Install and first grade"
lede = "Install the plug-in on Windows or Linux, then make a first grade with a shot you know well."
+++

## Requirements

- Windows 10/11 x64 or x86-64 Linux.
- DaVinci Resolve, set to use CUDA for GPU processing.
- An NVIDIA {{gpu}} GPU (GeForce GTX 16 or RTX 20 series) or newer, with a driver that supports CUDA {{cuda}}.

You do not need to install the CUDA Toolkit. The download includes the CUDA files the plug-in needs.

```warning
title = "GPU"
text = "Film-Juicer runs only on NVIDIA GPUs. Set DaVinci Resolve to CUDA GPU processing before you add **Juicer** to a node."
```

## Windows

1. Download [**{{windows_asset}}**]({{windows_url}}).
2. Close Resolve and run the installer.
3. Restart Resolve and find **Juicer** under **OpenFX → Negative-juice**.

## Linux

Download [**{{linux_asset}}**]({{linux_url}}). Choose the bundle under **Assets** on the [release page]({{release_url}}), not GitHub's source-code archives.

The v{{version}} bundle needs glibc {{glibc}} or newer and an NVIDIA driver that supports CUDA {{cuda}}. NVIDIA lists driver {{linux_driver}} for that version in its [CUDA {{cuda}} release notes]({{cuda_notes}}).

Film-Juicer has been reported working in Resolve on Arch and CachyOS. Other distributions have not been widely tested.

Close Resolve. When updating, first move the old `juicer.ofx.bundle` out of the OFX search directories: copying over it keeps files the new release no longer ships. Then, in a terminal opened in the folder that holds the download, run:

```sh
tar -xzf {{linux_asset}}
sudo mkdir -p /usr/OFX/Plugins/
sudo cp -a juicer.ofx.bundle /usr/OFX/Plugins/
```

Restart Resolve and find **Juicer** under **OpenFX → Negative-juice**.

### If the plug-in does not appear

Check the driver and system libraries:

```sh
nvidia-smi
getconf GNU_LIBC_VERSION
ldd /usr/OFX/Plugins/juicer.ofx.bundle/Contents/Linux-x86-64/juicer.ofx
```

Look for missing libraries or a `GLIBC_… not found` message, and confirm that Resolve is using CUDA. The driver library is loaded at runtime, so it does not appear in the `ldd` listing. If your glibc is older than {{glibc}}, you need a newer distribution or your own build of the plug-in.

## First grade

Start with an ungraded shot that you know well, ideally one with a face and some bright highlights.

1. Prepare a scene-linear signal and set **Input color space** to match its primaries. Leave **Decode input CCTF** off when the input is already linear. [Colour management](colour.html#input) lists the supported encodings.
2. Choose a **Film stock**. For a negative film, choose the **Print paper** too: the film's page in [Stocks](../stocks/index.html) suggests one. The defaults are {{film_default}} and {{print_default}}.
3. Set capture exposure with **Exposure Compensation Ev**. **Camera auto exposure** is on by default and follows changes in the image. Turn it off to set the exposure by hand.
4. Balance the print with **Print exposure** and the enlarger Y, M and C offsets.
5. Set **Output color space** and **Apply output CCTF** for the signal your next node expects. The default output is encoded sRGB, so change it if you return to a different working space.
6. Once colour and tone are in place, set the film format and refine grain, diffusion, halation and scanner finishing.

Get the exposure, print balance and colour management right before you add grain, dust or scratches.

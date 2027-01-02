# Kodak Kodachrome 64 Grain v2 reference

The [bank generator](../../../docs/grain-v2-bank-authoring.md) used the
Film-Juicer Kodachrome 64 CDF3 response and the
[fitted calibration](../calibration/kodachrome-64.json) with
`--stock kodak_kodachrome_64 --footprint 2 --footprint 37.5`.
The [manifest](../../../Resources/grain/kodachrome-64/manifest.json) records
the tool, calibration and payload digests. The
[bank notice](../../../Resources/grain/kodachrome-64/NOTICE.md) records the
calibration basis.

The Swift footprint fixtures cover 1, 2, 9.375, 32 and 37.5 texels.
The 3,360 signed Swift probes describe the frozen bank's lookup coordinates.
The production aperture witness exercises the positive lookup separately
with asymmetric physical C/M/Y densities, including Full, calibrated
proxy, integrated proxy and the transition.
[Native cases](../film_apertures_test.cpp)

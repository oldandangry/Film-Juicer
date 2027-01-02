# Extended colour vectors

[Input and transfer vectors](extended.json), the [AP1 output row](../output-color/acescct.json)
and [scanner binding digests](../../../../../tests/scanner/color-fixtures/ap1-binding.json)
are additive. They leave the original four-input and nine-output captures intact.
Tests read the stored words without running a generator.

The pairing reference is Spektrafilm OFX `tools/generate_profile_curves.py`,
SHA-256 `41b773792c93ba808f0617badd426288c8073a73a384eea2fae6145d9f937833`,
indices 3, 12, 6, 1, 0 and 25. The numerical reference is Colour 0.4.7,
the version locked by Spektrafilm at `3bb2c2d2801ff68b92019cf1dbcbb133d60832bc`.

| Input tag | Native RGB matrix | Reference decoder on normalised codes |
| --- | --- | --- |
| 4 | Retained DWG | `oetf_inverse_DaVinciIntermediate` |
| 5 | ACEScg | `log_decoding_ACEScct` |
| 6 | S-Gamut3.Cine | `log_decoding_SLog3`, normalised input, reflection output |
| 7 | ARRI Wide Gamut 3 | `log_decoding_ARRILogC3`, SUP 3.x, EI 800, linear scene exposure factor |
| 8 | ARRI Wide Gamut 4 | `log_decoding_ARRILogC4` |
| 9 | Retained sRGB | `sign(x) * abs(x)**2.4` |

Use the native Colour RGB colourspace matrices for rows 5–8. Float words are
IEEE binary32 stored as unsigned integers in row-major order. Round the sample
to binary32 before evaluating in binary64, then round the reference once.
The last three codes bracket each curve knee by one binary32 step.
For ACEScct output use `log_encoding_ACEScct`, including the two neighbours
of 0.0078125. Compare stored coefficients and pass-through words exactly.
For finite transfer and adapted values use an absolute bound of
`2e-6 * max(1, abs(reference))` to cover device functions and float matrix
arithmetic. Check the signs of normal nonzero transfer values separately.
Both Rust and CUDA compare the three decoder knee samples word for word.
Where both branches round identically, a word comparison cannot distinguish
them. The CUDA ACEScct encoder also uses a distinct test-only toe value
to check the breakpoint and its neighbours.

The paired charts must match exactly for raw samples, meter scale and
both camera exposures. The independent centre-weighted reference averages
the three raw channels per pixel and weights the result by a Gaussian
with sigma 0.2 times the long edge. Compare its reciprocal against the
meter scale using the same float arithmetic bound above. For each staged
output, evaluate the catalogue curve in binary64 on the observed linear
sample and compare the bounded code within 2e-6.

Use Colour's `matrix_chromatic_adaptation_VonKries` with the retained D65
or ACES source white and [0.96422, 1, 0.82521] as a distinct target white.
The CAT16 basis columns are adapted XYZ. For CAT02 multiply adapted XYZ by
the inverse of the retained sRGB matrix for the Mallett path. The mixed patch
uses linear samples 4–6. Compute the references in binary64 from the stored
input matrices and samples, rounding the inverse sRGB matrix to binary32.

For the catalogue, use Colour's AP1 forward and inverse matrices and the
existing ACES white. Multiply XYZ-to-AP1 by the retained DWG matrix in
ordered binary32. Hash the little-endian words with FNV-1a 64. The catalogue
hash combines the base, forward and inverse subhashes, kind 6 and the curve
subhash as five little-endian 64-bit words. For scanner binding, keep the
first [canonical vector](../../../../../tests/scanner/color-fixtures/scanner-binding-v1.json)
up to its last 112 bytes. Append XYZ-to-AP1, space 9, flags 3, 2 or 10,
schema 1, kind 6, six curve words and DWG-to-AP1, all little-endian 32-bit
words. The three digests cover encoded, clipped linear and unbounded linear.

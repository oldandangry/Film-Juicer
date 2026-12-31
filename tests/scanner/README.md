# DIR scanner inputs

`dir-half-grid.json` and the original expected results in
`dir-layouts.json` describe the filter through `4487d05f`. Keep both
files. The [current records](../dir/reference/README.md#controls-and-scanner-layouts)
use the scanner inputs to check the replacement filter and layouts.

## Print storage comparison

`DirLayouts.LargePrintSharesFourPlanes` in `JuicerScannerRouteTests`
compares dedicated and normal backing on the two ordinary edge cases.
With measurement approval, set `FJ_DIR_PRINT_GRID` to a JSON file
containing one additional four-pixel filter record in the same format as
an entry of `filters` in `layouts.json`. The test repeats the additional
raster in both orders. It checks all pitched words, including guards and
alpha. It reports the live device ledger before scanning, retained bytes
after rendering and elapsed times through host return and completion.
These observations use the linked test executable and synthetic tables.
Keep the variable unset for normal CTest runs.

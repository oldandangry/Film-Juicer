# Font provenance

The site serves Jost by Owen Earl, copyright 2020 The Jost Project Authors,
licensed under the SIL Open Font License 1.1. `OFL.txt` ships beside the font, as the licence
requires. Jost has no Reserved Font Name.

Both files come from the Google Fonts repository at commit
[`2aa2768a1ab6a957bc7a6623038282a862777038`](https://github.com/google/fonts/tree/2aa2768a1ab6a957bc7a6623038282a862777038/ofl/jost),
downloaded on 10 December 2026. The font is unmodified; only its file name
changed.

| File | Source path | Size (bytes) | SHA-256 |
| --- | --- | --- | --- |
| `Jost-Variable.ttf` | `ofl/jost/Jost[wght].ttf` | 134996 | `6343b70971000b04c5d401c96ae08ce371086135e999d5e1e1413039c0213076` |
| `OFL.txt` | `ofl/jost/OFL.txt` | 4384 | `1af3438a4d5f0ed2bdbc5751a5a67ebf6d537334161184b7fbb68503ef0ea0c5` |

- Font version 3.710, a variable font with a weight axis from 100 to 900
  (upright only; the site uses no italic).
- Google Fonts built it from [googlefonts/Jost](https://github.com/googlefonts/Jost)
  at commit `35f141c970538f1ed0f235789c19156b3ce2a762`.
- The shared TrueType file stays unchanged. For Home, the generator also
  embeds a WOFF subset of printable ASCII (U+0020 through U+007E) from that
  file using the pinned fonttools package. It retains the variable weight
  axis and is used only while the shared font is unavailable. The same OFL
  covers both. The build never writes the subset into the source tree.
- `OFL.txt` is byte-identical to upstream, including one line that ends in a
  space. `.gitattributes` exempts it from whitespace checks for that reason.

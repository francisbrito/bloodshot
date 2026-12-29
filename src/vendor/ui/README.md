# Vendored `pkg/ui` headers

These 11 files are a snapshot of the native headers from `anomalyco/blood`
`v0.0.23` (`f3fc22cb0beab5bef698feaf274a7d472deb61af`, MIT license) under
`pkg/ui/`. Eight are unmodified, byte for byte. Three carry local additions:

- `mac/shaders.metal.inc`: the hardware-MSAA triangle shaders (`tri_hw_*`), the
  instanced skin shaders (`skin_hw_*`) and the instanced stroke shaders
  (`stroke_*`).
- `mac/ui_types.h`: the `StrokePoint` and `StrokeQuadUniforms` structs with
  their layout assertions.
- `mac/ui_types.metal.inc`: the Metal declarations of the same two structs.

The additions only insert lines: no line of the snapshot is changed or removed.

They are vendored here so `bloodshot` can be fetched and compiled as a
standalone `blood pkg` dependency without reaching outside the package root into
a workspace `pkg/ui/` checkout. Do not edit the other eight by hand; keep all of
them in sync with `scripts/BLOOD_SHA`, and carry the additions over when
updating the snapshot.

`./scripts/bloodshot static` compares all 11 files with `pkg/ui/` whenever it is
present. That check currently fails, as expected, for the three files above and
only for them; a difference in any other file is a real error.

Remove this directory once Blood exports C include directories from FFI
dependencies.

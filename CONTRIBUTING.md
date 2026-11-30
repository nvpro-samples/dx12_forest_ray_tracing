# Contributing

## Working on the code

- Start with [IMPLEMENTATION_NOTES.md](IMPLEMENTATION_NOTES.md) and
  [docs/DX12_PORTING_GUIDE.md](docs/DX12_PORTING_GUIDE.md). `src/dx12/`
  combines nvpro_core2's `nvdx12` / `nvdx12app` helpers with the application's
  partitioned TLAS / cluster wrappers. GPU-specific module files use the `*_dx12.{hpp,cpp}` suffix.
- HLSL shaders compile at runtime with DXC: Shader Model 6.6 for compute,
  6.9 for the heightmap OMM ray queries, and 6.9 / 6.10 for ray tracing.
  Keep shared `*_shaderio.h` layouts identical in C++ and HLSL.
  `DXFOREST_VALIDATE_SHADERS=ON` (the default) also checks the HLSL sources,
  test shaders and OMM bake kernel at build time, with default defines. The
  runtime variants (the rgba32f output of DLSS Off (accumulation),
  `FOREST_NO_TRIFETCH` from `DXFOREST_NO_TRIFETCH`, `FOREST_PTLAS_UPDATE_PATH=1`) compile only when the
  app runs, so exercise the affected path.
- Keep shared algorithms, configuration behavior and user-facing controls
  consistent with the other forest sample. Explain API-specific differences
  where they affect the interface or data flow.
- Use the repository's `.clang-format` with clang-format 19.1.5 on changed
  C++ lines. Keep comments focused on current behavior, ownership and
  constraints. Avoid adding abstractions when direct code is clearer.
- A development build loads shaders from the source tree; `package.py`
  collects the runtime shader sources and DLLs for distribution. Update its
  allow-list and `docs/package_readme.md` when runtime dependencies change.

## Testing

After following the README build recipe, run the checks that need no GPU or
scene content:

```powershell
ctest --test-dir _build -C RelWithDebInfo -LE gpu --output-on-failure
```

This runs the ommlod tests, `capture_image_test` (image encoding and safe
file replacement), `audio_offline_test` (built with `DXFOREST_ENABLE_AUDIO`;
the audio mix rendered without a device and checked for clipping, fades, slice
envelopes and hand-overs) and, when Python 3.10 or newer was found at
configure time, the packaging tests. Packaging checks can also run directly:

```powershell
python -m unittest discover -s tests -p test_package.py
```

On a supported GPU, run the backend and headless application checks:

```powershell
ctest --test-dir _build -C RelWithDebInfo -L gpu --output-on-failure
```

The GPU group also runs `dx12_conformance_test`. These tests use small generated
resources and need no scene assets. Run `_bin\RelWithDebInfo\dx12_app_test.exe`
directly to include the windowed ImGui/screenshot check. Adjust paths and
configuration names for your build.

For changes to rendering, baking or configuration, also load a representative
scene and exercise the affected feature. Report the GPU, driver, build
configuration, relevant options, results and any unavailable checks with the
change. A backend smoke test does not validate the full forest pipeline.

## Developer Certificate of Origin

#### Signing Off Your Work

* We require that all contributors "sign-off" on their commits. This certifies that the contribution is your original work, or you have rights to submit it under the same license, or a compatible license.

  * Any contribution which contains commits that are not Signed-Off will not be accepted.

* To sign off on a commit you simply use the `--signoff` (or `-s`) option when committing your changes:
  ```bash
  $ git commit -s -m "Add cool feature."
  ```
  This will append the following to your commit message:
  ```
  Signed-off-by: Your Name <your@email.com>
  ```

* Full text of the DCO (https://developercertificate.org/):

  ```
    Developer Certificate of Origin
    Version 1.1

    Copyright (C) 2004, 2006 The Linux Foundation and its contributors.

    Everyone is permitted to copy and distribute verbatim copies of this
    license document, but changing it is not allowed.


    Developer's Certificate of Origin 1.1

    By making a contribution to this project, I certify that:

    (a) The contribution was created in whole or in part by me and I
        have the right to submit it under the open source license
        indicated in the file; or

    (b) The contribution is based upon previous work that, to the best
        of my knowledge, is covered under an appropriate open source
        license and I have the right under that license to submit that
        work with modifications, whether created in whole or in part
        by me, under the same open source license (unless I am
        permitted to submit under a different license), as indicated
        in the file; or

    (c) The contribution was provided directly to me by some other
        person who certified (a), (b) or (c) and I have not modified
        it.

    (d) I understand and agree that this project and the contribution
        are public and that a record of the contribution (including all
        personal information I submit with it, including my sign-off) is
        maintained indefinitely and may be redistributed consistent with
        this project or the open source license(s) involved.
  ```

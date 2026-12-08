# stb

These unmodified single-file libraries come from two upstream repositories:

| File | Version | Upstream | Commit |
|---|---|---|---|
| `include/stb_image.h` | 2.34 | [nothings/stb](https://github.com/nothings/stb) | `6b5799bae8a1fe3792691ef4b72ae26434c3e799` |
| `include/stb_image_write.h` | 1.19 | [nothings/stb](https://github.com/nothings/stb) | `6b5799bae8a1fe3792691ef4b72ae26434c3e799` |
| `include/stb_image_resize2.h` | 2.51 | [nothings/stb_image_resize](https://github.com/nothings/stb_image_resize) | `a4f303e34a92d1410d510cbe85a1781ce4b8c9fd` |

`stb_image_resize2.h` was moved out of `nothings/stb` into its own repository, so the files
are tracked separately.

Each file is offered under the MIT license or as public domain, as stated at the end of the
file. [LICENSE](LICENSE) is the `nothings/stb` copy; the `nothings/stb_image_resize` copy
differs only in its introductory sentence.

The root build configuration exposes the headers through the build-only `stb` interface
target. They are compiled into `rad` by `src/rad/IO/Image.cpp` with static linkage and are not
installed.

To update, replace each file with the one from a reviewed, pinned upstream commit, update the
table above, and run the `Image` tests. Do not edit the files locally. `stb_image` decodes
untrusted input, so follow upstream security fixes.
